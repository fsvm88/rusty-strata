# Mixtral on the native Vulkan engine (queue item 6)

Status: **done on synthetic files 2026-12-29**; real-file parity/speed is open (the real file is not here), experts are
resident with no cache, and the f32 KV cache is the only format.

## What was built

`crates/strata-vulkan/src/mixtral.rs` (`MixtralVk`, re-exported from `lib.rs`) follows the `Qwen2Vk` structure on the
same shared `Vulkan`/`Pipes` device and shared matrix/activation/cooperative-GEMM helpers from `qwen35.rs`.

- **Attention:** `attn_norm` RMS norm, Q/K/V/output projections (F32/F16/BF16 or Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL),
  optional `attn_{q,k,v}.bias` added with the rust-gpu `bias::add_bias_rows` kernel, **NORM RoPE** (adjacent pairs, no
  QK-norm) through the new rust-gpu `rope::rope_norm` kernel (same push-constant layout as `rope_neox`, `mul_add` matching
  the CPU `rope_text_interleaved_scaling`), ungated causal GQA over an f32 KV cache (`attention_prompt`), residual.
- **MoE:** `ffn_norm`, F32 router, softmax/top-k **with renormalisation** (`route_fast` for one token, `route_t` for
  chunks; push constant `norm = 1`), routed gate/up/SwiGLU/down experts with the chunk gather-scatter path, no shared
  expert, and the residual folded into `moe_combine_t` (`has_sh = 0`).
- **Prefill/decode:** one path for both, batched 64-token chunks, CPU embedding-row lookup and device output head. Tied
  output falls back to `token_embd.weight` when `output.weight` is absent, as the CPU engine does. Non-none RoPE scaling
  is refused by name; dense llama and foreign architectures are refused by model load.
- **Slots/state:** `MixtralVk::{state, install_state, slot_bytes, load_slot}` use the CPU `SeqState` and
  `Slot::encode_mixtral` / `Slot::into_mixtral` layout (one f32 KV cache per layer, first `pos` cells).
- **Server:** `VulkanModel::Mixtral(Box<MixtralVk<'static>>)`; `Arch::Mixtral` opens on `MixtralVk` with f32 KV only
  (other `--kv` refused), lazy load, slots save/restore/resave, repeat-prompt session reuse and lookup drafts via slot
  snapshots (`device_mark` false), typed context-overflow mapping, `device_select` accepts Mixtral and refuses
  `qwen4`-only options by name.

## Evidence (synthetic `tiny_mixtral_opts`, seed 11, 3 layers, width 64, 4 query / 2 kv heads, QKV biases, NORM RoPE,
8 experts top-2 renormalised, no shared expert)

- `cargo test -p strata-vulkan --lib mixtral::tests`: **6 passed**
  - F32 decode 4 tokens vs CPU worst rel **1.49e-6**, top-1 equal
  - Q8_0 decode 4 tokens vs CPU **0e0**, top-1 equal
  - Tied-output (no `output.weight`) quantised prefill vs CPU top-1 equal (worst rel <2e-5)
  - 3-token prefill and slot round-trip: device slot decoded by the CPU into `into_mixtral`, restored next token top-1
    equal, device slot reload/resave bytes identical, CPU slot installed on device <2e-5
  - 66-token multi-chunk prefill vs CPU `forward_batch` <2e-5
  - Reset reproduces token 0; bad token / context / empty-prefill refusals; foreign architecture refused
- `cargo test -p strata-server --features vulkan --test vulkan_mixtral`: **6 passed** (greedy tokens equal CPU engine,
  typed context overflow, lazy load, slot save/restore/resave, repeat-prompt session reuse, lookup drafts keep text)
- `device_select`: **32 passed** with the Vulkan feature, including Mixtral acceptance with f32 KV and
  f16/int8/q4_0/k8v4 refusals
- clippy lib (panic policy) and all-targets clean for both crates
- full `scripts/ci.sh` green after the item-6 commit (`61b54ae2`): **589 s, 2,857 default tests passed (194 skipped),
  1,063 device tests passed (8 skipped), 760/780 requirements**.

## Open

- Real-file Mixtral parity/speed (file absent; no ~10 s 3x benchmark possible here).
- Resident experts, no placement/cache or device mark/rewind; f32 KV only; cooperative prompt GEMMs are inherited from
  the shared helper and not separately benchmarked on a real Mixtral file.
