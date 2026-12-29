# `qwen3moe` on the native Vulkan engine (queue item 4)

Status: **done on synthetic files 2026-12-29**; dense `qwen3` is queue item 7, real-file parity/speed is open (the real
file is not here), experts are resident with no cache, and MTP is not part of `qwen3moe` (the CPU engine refuses it).

## What was built

`crates/strata-vulkan/src/qwen3.rs` (`Qwen3Vk`, re-exported from `lib.rs`) is a whole `qwen3moe` model on one shared
`Vulkan`/`Pipes` device, reusing the shared matrix/activation/cooperative-GEMM helpers from `qwen35.rs` and the matrix
preparation in `weights.rs`.

- **Layer:** `attn_norm` RMS norm, Q/K/V/output projections (F32/F16/BF16 or Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL),
  per-head Q/K RMS norm and NEOX RoPE (`rope_neox`, all `head_dim` rotated), ungated causal GQA over an f32 KV cache
  (`attention_prompt`), residual; `ffn_norm`, F32 router, softmax/top-k with renorm (`route_fast` for one token,
  `route_t` for chunks), routed gate/up/SwiGLU/down experts and `moe_combine_t` with the residual folded in. No shared
  expert and no biases (the CPU `qwen3moe` rejects both).
- **Prefill/decode:** one path for both, with batched 64-token chunks (chunk scratch padded to 128 rows for the shared
  cooperative prompt GEMMs on production widths; careful: the shared helper's coop path thresholds apply when
  `n_embd >= 1024`), CPU embedding-row lookup and device `output_norm`/head. Tied embeddings are supported when
  `output.weight` is absent (the output matrix is loaded from `token_embd.weight`). Dense `qwen3` is refused with a
  named error (queue item 7). Files carrying non-none RoPE scaling are refused by name.
- **Slots/state:** `Qwen3Vk::{state, install_state, slot_bytes, load_slot}` use the CPU `SeqState` and
  `Slot::encode_qwen3` / `Slot::into_qwen3` layout (one f32 KV cache per layer, first `pos` cells).
- **Server:** `VulkanModel::Qwen3(Box<Qwen3Vk<'static>>)`; `Arch::Qwen3Moe` opens on `Qwen3Vk` with f32 KV only (other
  `--kv` refused), lazy load, slots save/restore/resave, repeat-prompt session reuse and lookup drafts via slot
  snapshots (`device_mark` false), typed context-overflow mapping, `device_select` accepts `qwen3moe`.
  qwen4-only expert/profile/cache options and `--mtp` stay refused.

## Evidence (synthetic `tiny_qwen3moe_opts`, seed 11, 3 layers, width 64, 4 query / 2 kv heads, 8 experts top-2)

- `cargo test -p strata-vulkan --lib qwen3::tests`: **6 passed**
  - F32 decode 4 tokens vs CPU worst rel **1.19e-6**, top-1 equal
  - Q8_0 decode 4 tokens vs CPU **0e0**, top-1 equal
  - Tied-output (no `output.weight`) quantised prefill vs CPU top-1 equal (worst rel < 2e-5)
  - 3-token prefill, slot round-trip (device -> CPU slot -> device, resaved bytes equal, restored next token 0e0),
    CPU slot installed on device, 66-token multi-chunk prefill vs CPU `forward_batch` < 2e-5, reset reproduces token 0,
    dense-sibling refusal
- `cargo test -p strata-server --features vulkan --test vulkan_qwen3`: **6 passed** (greedy tokens equal CPU engine,
  typed context overflow, lazy load, slot save/restore/resave, repeat-prompt session reuse, lookup drafts keep text)
- `device_select`: 30 passed with the Vulkan feature (39 with `vulkan,hip,gpu`), including qwen3moe acceptance with
  f32 KV and f16/int8/q4_0/k8v4 refusals
- clippy lib (panic policy) and all-targets clean for both crates
- full `scripts/ci.sh` green after the item-4 commit: **564 s, 2,843 default tests passed (194 skipped), 1,049 device
  tests passed (8 skipped), 760/780 requirements**.

## Open

- Real-file `qwen3moe` parity/speed (file absent when item 4 was tested; a real file is now being fetched). Dense
  `qwen3` was added on synthetic files in queue item 7 (`research/qwen3-dense-vulkan-port.md`).
- Resident experts, no placement/cache or device mark/rewind; f32 KV only; cooperative prompt GEMMs are inherited from
  the shared helper and not separately benchmarked on a real `qwen3moe` file.
