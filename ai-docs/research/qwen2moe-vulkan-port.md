# `qwen2moe` on the native Vulkan engine (queue item 5)

Status: **done on synthetic files 2026-12-29**; real-file parity/speed is open (the real file is not here), experts are
resident with no cache, and the f32 KV cache is the only format.

## What was built

`crates/strata-vulkan/src/qwen2.rs` (`Qwen2Vk`, re-exported from `lib.rs`) follows the `Qwen3Vk` structure on the same
shared `Vulkan`/`Pipes` device and shared matrix/activation/cooperative-GEMM helpers from `qwen35.rs`.

- **Attention:** `attn_norm` RMS norm, Q/K/V/output projections (F32/F16/BF16 or Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL),
  optional `attn_{q,k,v}.bias` added with the rust-gpu `bias::add_bias_rows` kernel (`shaders/rust/src/bias.rs`), NEOX
  RoPE (`rope_neox`, no QK-norm), ungated causal GQA over an f32 KV cache (`attention_prompt`), residual.
- **MoE:** `ffn_norm`, F32 router, softmax/top-k **without renormalisation** (`route_fast` for one token, `route_t` for
  chunks; push constant `norm = 0`), routed gate/up/SwiGLU/down experts with the chunk gather-scatter path, a shared
  expert of width `n_ff_shexp` with its sigmoid gate (`ffn_gate_inp_shexp.weight`, applied inside `moe_combine_t` with
  `has_sh = 1`), and the residual folded into the combine.
- **Prefill/decode:** one path for both, batched 64-token chunks, CPU embedding-row lookup and device output head. The
  CPU engine requires an untied `output.weight` for `qwen2moe` (no tied fallback, S17c); Vulkan matches that and refuses
  a file without it. Non-none RoPE scaling is refused by name. Other architectures are refused by model load.
- **Slots/state:** `Qwen2Vk::{state, install_state, slot_bytes, load_slot}` use the CPU `SeqState` and
  `Slot::encode_qwen2` / `Slot::into_qwen2` layout (one f32 KV cache per layer, first `pos` cells).
- **Server:** `VulkanModel::Qwen2(Box<Qwen2Vk<'static>>)`; `Arch::Qwen2Moe` opens on `Qwen2Vk` with f32 KV only (other
  `--kv` refused), lazy load, slots save/restore/resave, repeat-prompt session reuse and lookup drafts via slot
  snapshots (`device_mark` false), typed context-overflow mapping, `device_select` accepts `qwen2moe` and refuses
  `qwen4`-only options by name.

## Evidence (synthetic `tiny_qwen2moe_opts`, seed 11, 3 layers, width 64, 4 query / 2 kv heads, QKV biases, shared expert
width 64, 8 routed experts top-2 unnormalised)

- `cargo test -p strata-vulkan --lib qwen2::tests`: **6 passed**
  - F32 decode 4 tokens vs CPU worst rel **1.91e-6**, top-1 equal
  - Q8_0 decode 4 tokens vs CPU **0e0**, top-1 equal
  - 3-token prefill and slot round-trip: device slot decoded by the CPU into `into_qwen2`, restored next token top-1
    equal, device slot reload/resave bytes identical, CPU slot installed on device <2e-5, resaved device slot equal
  - 66-token multi-chunk prefill vs CPU `forward_batch` <2e-5
  - Reset reproduces token 0; bad token / context / empty-prefill refusals; missing `output.weight` refused; foreign
    architecture refused
- `cargo test -p strata-server --features vulkan --test vulkan_qwen2`: **6 passed** (greedy tokens equal CPU engine,
  typed context overflow, lazy load, slot save/restore/resave, repeat-prompt session reuse, lookup drafts keep text)
- `device_select`: **31 passed** with the Vulkan feature, including `qwen2moe` acceptance with f32 KV and
  f16/int8/q4_0/k8v4 refusals
- clippy lib (panic policy) and all-targets clean for both crates
- full `scripts/ci.sh` green after the item-5 commit (`5db139b8`): **567 s, 2,850 default tests passed (194 skipped),
  1,056 device tests passed (8 skipped), 760/780 requirements**.

## Real-file evidence (`Qwen1.5-MoE-A2.7B-Chat-Q4_K_M.gguf`, 9,496,236,768 bytes, seed prompt `[760, 6511, 314, 9338, 369]`)

- The file carries Q4_K/Q6_K/Q8_0/F32 and 12 layers of Q5_0 expert-down tensors. `weights.rs` now repacks Q5_0
  blocks (22 bytes: f16 scale + 32 high bits + 16 nibbles) to the aligned signed-int8 Q8_0 device layout (values are
  5-bit minus 16) so the existing exact Q8_0 matvec kernels compute them; all matrix-role policies accept Q5_0.
- `tests/moe_real.rs` `qwen2moe_real_matches_cpu` (`--ignored --release`): 5-token prefill vs CPU rel **5.501e-2**
  of row max, top-1 equal (`600`), 4 greedy continuation tokens equal; `STRATA_REAL_SPEED=1` calibrated 329
  steps/run at ~30.3 ms/token (context 2048, f32 KV): **10.33 / 11.37 / 12.63 s = 31.84 / 28.95 / 26.05 tok/s**
  (runs slowed while other downloads/load were active; spread noted).
- The older `Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf` file is also on disk but uses Q2_K/Q3_K, which Vulkan still refuses.
- Full `scripts/ci.sh` green after the Q5_0 repack commit (`f90275a6`): **522 s, 2,868 default tests passed
  (202 skipped), 1,072 device tests passed (8 skipped), 760/780 requirements**.

## Open

- Resident experts, no placement/cache or device mark/rewind; f32 KV only; cooperative prompt GEMMs are inherited from
  the shared helper and not separately benchmarked on the real `qwen2moe` file; Q2_K/Q3_K kinds remain unsupported.
- Real-file parity is approximate (5.50e-2 of row max; top-1 and 4 greedy tokens equal), not CPU bit identity.
