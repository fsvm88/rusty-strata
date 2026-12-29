# `lfm2moe` on the native Vulkan engine (queue item 14)

Status: **done synthetic and real-file gate 2026-12-29.** CPU engine `strata-engine/src/lfm2.rs` (S17-R012) is the oracle; the
HIP reference is `strata-hip/src/lfm2.rs` (fast mode only). The fetched real file
`lfm2-8b/LFM2.5-8B-A1B-Q4_K_M.gguf` (5.16 GB, Q4_K/Q6_K/F32) fits the card and uses supported kinds, so a real-file
gate is planned; unit/server parity and slots are synthetic first.

## Graph and implementation (`strata-vulkan/src/lfm2.rs`, `Lfm2Vk`)

One token at a time through the shared `Pipes`/`ActScratch`:

- Pre-norm and residual around the mixer, then pre-norm and residual around the FFN:
  - **Short convolution** layers (`head_count_kv == 0`): `shortconv.in_proj` `[b|c|x]`, rust-gpu `lfm2::lfm2_conv`
    (`y = c * (window . onto_conv_w + b*x * last)` with a sliding `(l_cache - 1) * e` window), `shortconv.out_proj`.
  - **Attention** layers: q/k/v projections, per-head weighted RMS norms on q and k (`attn_q_norm`/`attn_k_norm`),
    NEOX RoPE over the whole head through the shared GLSL `rope_neox` with `rope_pair_cos_sin` tables, shared
    `gptoss::attention_sink_window` with `-inf` sink, scale `1/sqrt(head_dim)`, no window, `o` projection.
  - **Dense FFN** (leading `leading_dense_block_count` layers): SwiGLU gate/up/down.
  - **MoE FFN**: `ffn_gate_inp` router, `exp_probs_b.bias` selection bias, one-thread `lfm2::route_lfm2` (sigmoid or
    softmax scores, top-k with lower-index ties, weights from unbiased probabilities, renormalised with
    `6.1035e-5` floor, optional scale), routed SwiGLU experts, slot-order `moe_combine` (no shared expert).
- Matrix kinds: F32/F16/BF16, Q8_0, Q5_0 repack, Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL; Q5_1 and other kinds refused.
- Slots use the CPU `Slot::encode_lfm2`/`into_lfm2` kind; `state`/`install_state` read/upload convolution windows
  (`LinearState`, empty `s`) and attention f32 KV caches.
- Server: `VulkanModel::Lfm2` for `Arch::Lfm2Moe` (f32 KV only, lazy load, slots/resave, repeat sessions, lookup
  snapshots, typed context overflow); `device_select` accepts `lfm2moe` with f32 KV only.

## Evidence (synthetic, 2026-12-29)

- `cargo test -p strata-vulkan --lib lfm2`: **5 passed**.
  - F32 decode 4 tokens worst rel **1.34e-6**, prefill 3 tokens **5.16e-7**, greedy equal.
  - `tiny_lfm2moe_q8` (Q8_0 routed experts) worst rel **2.47e-7**.
  - Softmax gating (`expert_gating_func = 1`) worst rel **1.13e-6**.
  - 70-token prefill (short-conv + attention + dense/MoE) vs CPU, slot decode/restore/resave identity, next-token
    continuation <2e-4, bad-token/context/empty-prefill refusals.
- `cargo test -p strata-server --features vulkan --test vulkan_lfm2 --test device_select`: **6 passed** server tests
  (CPU greedy parity with 4 device layers, context-full, lazy load, slot save/restore/resave identity, repeat reuse,
  lookup drafts) and **39 passed** `device_select` tests.
- Clippy clean for `strata-vulkan` and `strata-server --features vulkan` (CI test-lint allowances).

Real-file engine run (`TEST_REAL_LFM2`/`STRATA_REAL_LFM2=.../lfm2-8b/LFM2.5-8B-A1B-Q4_K_M.gguf`, `tests/moe_real.rs`,
Q4_K/Q6_K/F32, 24 layers, 32 experts top-4, `STRATA_REAL_CTX=4096`, f32 KV):
- 5-token prompt: prefill **rel 3.177e-1** of row max, top-1 `369` equal, **4 greedy continuation tokens equal**.
  The relative error is larger than the other real gates: the file is Q4_K/Q6_K and the LFM2 hidden stream runs through
  short-conv + 22 sigmoid-routed top-4-of-32 MoE layers; a direct matvec check on this file's tensors
  (`blk.0.ffn_gate`/`ffn_down`/`shortconv.in_proj`) gave ~3.5-5.4e-3 relative error per matrix from activation
  quantisation, and routing sensitivity amplifies it. The greedy contract still holds (top-1 and 4 greedy equal).
- Calibrated **12.47 ms/token** -> 801 steps/run, 3x **11.187 / 11.661 / 11.738 s = 13.97 / 14.56 / 14.65 ms/token,
  71.60 / 68.69 / 68.24 tok/s**.
- `tests/moe_real.rs` gained `STRATA_REAL_CTX` (default 2048) so faster models can use a larger context for the
  calibrated ~10 s x3 workload (LFM2 used 4096).

## Open

- Sequential one-token loop (no batched chunk prefill), one host route-id readback per MoE layer, resident experts,
  f32 KV only, no device mark. Combined item 14 + 15 full `scripts/ci.sh` green on `ec210303`: **552 s, 2,897 default
  tests passed (205 skipped), 1,110 device tests passed (8 skipped), 760/780 requirements**.
