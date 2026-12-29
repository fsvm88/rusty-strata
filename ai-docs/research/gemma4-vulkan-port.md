# `gemma4` on the native Vulkan engine (queue item 12)

Status: **done on synthetic files 2026-12-29; real-file run blocked.** CPU engine `strata-engine/src/gemma4.rs`
(S17-R013) is the oracle; the HIP reference is `strata-hip/src/gemma4.rs` (fast mode only, layer split). The fetched
real file `gemma4-26b/gemma-26B-A4B-it-UD-Q4_K_M.gguf` (16.95 GB) mixes Q8_0/Q4_K/**Q5_1**/F32 and exceeds the 16 GB
card; Q5_1 has no Vulkan matrix kernel and the whole-model engine is resident only, so no real-file parity or speed
number is claimed.

## Graph and implementation

`crates/strata-vulkan/src/gemma4.rs` (`Gemma4Vk`) runs one token at a time through the shared `Pipes`/`ActScratch`
kernels:

- Attention: RMS norm, q/k projections, optional v projection (when absent the raw k projection is the value), per-head
  weighted RMS norms on q and k (`attn_q_norm`/`attn_k_norm`) and unweighted on v (`ones` gain), NEOX RoPE over
  `rope.dimension_count` with the host-made `(cos, sin)` table (`rope_freqs` factors on full layers, none on sliding
  layers), shared `gptoss::attention_sink_window` with a `-inf` sink, score scale 1.0, sliding window on SWA layers
  (per-layer head widths and KV head counts), `o` projection, post-attention norm + residual.
- FFN: dense GELU MLP (`gate`/`up`/`down`) with the new rust-gpu `gemma4::gelu_mul` (binary16 round trips matching the
  CPU `ggml` table, including the `-10..10` clamp); when `ffn_gate_inp.weight` exists, a parallel routed branch:
  router input `rms_norm(attn_out) * (ffn_gate_inp.scale / sqrt(n_embd))` folded into the norm gain, device `route_fast`
  (softmax, top-k, renormalised), per-expert GEGLU (`gemma4::gelu_mul`) + down (`ffn_down_exps.scale` applied by
  `gemma4::scale`), slot-order `moe_combine`, then `post_ffw_norm_1(mlp) + post_ffw_norm_2(routed)`.
- `post_ffw_norm`, residual with `attn_out`, optional `layer_output_scale` (`gemma4::scale`).
- Embedding is the CPU engine's `Gemma4::embed` (already scaled by `sqrt(n_embd)`); the head is device RMS norm + output
  matvec (tied `token_embd.weight` fallback), with the logit softcap applied on the host.
- Matrix kinds: F32/F16/BF16, Q8_0, Q5_0 (shared repack), Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL; Q5_1 and other kinds refused.
- Slots use the CPU `Slot::encode_gemma4`/`into_gemma4` kind (per-layer variable row widths); `state`/`install_state`
  read and upload the per-layer f32 KV caches.
- Server: `VulkanModel::Gemma4` for `Arch::Gemma4` (f32 KV only, lazy load, slots/resave, repeat sessions, lookup
  snapshots, typed context overflow); `device_select` accepts `gemma4` with f32 KV only. KV is device memory
  (`KvUsage { device: Some, host: None }`).
- New rust-gpu kernels in `crates/strata-vulkan/shaders/rust/src/gemma4.rs`: `gelu_mul` (3 bindings, 4-byte push) and
  `scale` (1 binding, 8-byte push), loaded in `Pipes` with `attn`.

## Evidence (synthetic, 2026-12-29)

- `cargo test -p strata-vulkan --lib gemma4`: **4 passed**.
  - F32 decode 4 tokens worst rel **4.07e-7**, greedy equal; prefill 3 tokens **1.91e-7**.
  - `tiny_gemma4_q8` (Q8_0 routed experts) decode worst rel **2.43e-6**.
  - 70-token prefill (sliding window + full layers + MoE) vs CPU, slot decode/restore/resave identity, next-token
    continuation <2e-4.
  - Bad-token/context/empty-prefill refusals.
- `cargo test -p strata-server --features vulkan --test vulkan_gemma4 --test device_select`: **6 passed** server
  tests (CPU greedy parity, context-full, lazy load, slot save/restore/resave identity, repeat reuse, lookup drafts)
  and **37 passed** `device_select` tests (`vulkan_gemma4_accepts_f32_and_refuses_other_kv_or_qwen4_options`).
- Clippy clean for `strata-vulkan` and `strata-server --features vulkan` (CI test-lint allowances).
- Full `scripts/ci.sh` on `84e06c69`: passed fmt, clippy-default, clippy-panic-policy, test-default (**2,879 passed,
  203 skipped**), test-doc, clippy-device, check-gpu/hip/vulkan-alone; `test-device` stopped on one unrelated
  `strata-cli::offload_auto serve_auto_with_an_option_the_offload_refuses_is_the_cpu_engine` failure (health showed
  Vulkan matvec with the expert store off instead of CPU; consistent with the test's ephemeral-port rebind race, root
  cause not proven). The single test and the full 12-test `offload_auto` file passed on rerun; the full CI rerun on `68d90e51`
  (item 13 merged) was green: **558 s, 2,885 default tests passed (203 skipped), 1,096 device tests passed (8 skipped),
  760/780 requirements**.

## Open

- Real-file run: `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` needs Q5_1 matrix support and an expert store/offload (16.95 GB
  whole-resident exceeds the 16 GB card on this machine); no real Gemma 4 speed or reply gate was run.
- Sequential one-token loop (no batched chunk prefill), one host route-id readback per MoE layer; resident experts, no
  expert cache, f32 KV only, no device mark.
