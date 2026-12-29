# Dense `qwen3` on the native Vulkan engine (queue item 7)

Status: **done on synthetic files 2026-12-29**; real-file parity/speed is open (the real file is not here), and the f32
KV cache is the only format.

## What was built

`Qwen3Vk` (`crates/strata-vulkan/src/qwen3.rs`, queue item 4) now runs the dense `qwen3` sibling (`Arch::Qwen3`) as well
as `qwen3moe`. The CPU loader `Qwen3Moe::load` already handles both (`Qwen3MoeHparams::n_expert == 0` for dense `qwen3`,
with `ffn_gate/up/down.weight` and width `n_ff`); the Vulkan engine follows it:

- **Attention:** unchanged from item 4 (QK-norm, NEOX RoPE, ungated GQA, f32 KV).
- **Dense FFN:** `Qwen3Layer` loads `ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight` (F32/F16/BF16 or the same
  quantised kinds as the MoE matrices) when `n_expert == 0`; `record_moe_prep` runs `gate`/`up`/SwiGLU/`down` on the
  normed FFN input and adds the residual into `final_out`, skipping the router and expert routing. Dense layers never
  call the MoE combine or route kernels (and `Pipes::load` skips the MoE pipelines for dense).
- **Prefill/decode/slots/server:** one 64-token chunk path for decode and prefill as before; slots use the same CPU
  `Slot::encode_qwen3` / `Slot::into_qwen3` kind (the CPU shares the kind for dense `qwen3`); `VulkanModel::Qwen3`
  serves `Arch::Qwen3Moe` or `Arch::Qwen3` with f32 KV only, lazy load, slots/sessions/lookup snapshots and typed
  context overflow. The old "dense qwen3 refused" check is gone; foreign architectures are still refused by model
  load, and non-none RoPE scaling is still refused.
- **Docs/queue:** queue row 7, README index and architecture summary updated.

## Evidence (synthetic `tiny_qwen3_dense_opts`, seed 11, 3 layers, width 64, QK-norm, dense SwiGLU width 96)

- `cargo test -p strata-vulkan --lib qwen3::tests`: **8 passed**
  - Dense F32 decode 4 tokens vs CPU worst rel **1.536e-6**, top-1 equal
  - Dense Q8_0 decode 4 tokens vs CPU **0e0**, top-1 equal
  - Dense 3-token prefill, slot round-trip (`into_qwen3`, device restore 0e0, CPU slot installed on device),
    and 66-token multi-chunk prefill vs CPU `<2e-5`
  - Existing `qwen3moe` tests unchanged; foreign-architecture refusal replaces the old dense-sibling refusal
- `cargo test -p strata-server --features vulkan --test vulkan_qwen3`: **7 passed**, including
  `qwen3_dense_vulkan_engine_matches_the_cpu_engine_tokens` (greedy tokens equal CPU, arch `qwen3`, 3 device layers)
- `device_select`: **33 passed** with the Vulkan feature, including dense `qwen3` acceptance with f32 KV and
  f16/int8/q4_0/k8v4 refusals
- clippy lib (panic policy) and all-targets clean for both crates; fmt clean
- full `scripts/ci.sh` green after the item-7 commit (`a3db3f0e`): **558 s, 2,860 default tests passed (194 skipped),
  1,065 device tests passed (8 skipped), 760/780 requirements**.

## Real-file evidence (`Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, 2,497,281,120 bytes, seed prompt `[760, 6511, 314, 9338, 369]`)

- `crates/strata-vulkan/tests/moe_real.rs` (`qwen3_dense_real_matches_cpu`, `--ignored --release`):
  - 5-token prefill vs CPU last logits rel **2.957e-2** of row max, top-1 equal (`320`), 4 greedy continuation tokens
    equal between CPU and Vulkan
  - `STRATA_REAL_SPEED=1` calibrated 441 steps/run at ~22.65 ms/token (context 2048, f32 KV): **10.14 / 10.49 /
    12.21 s = 43.49 / 42.04 / 36.13 tok/s** (run 2 slower while background model downloads were active; spread noted)
- Full `scripts/ci.sh` green after the item-7 commit (`a3db3f0e`): **558 s, 2,860 default tests passed (194 skipped),
  1,065 device tests passed (8 skipped), 760/780 requirements**.

## Open

- f32 KV only; cooperative prompt GEMMs are inherited from the shared helper and not separately benchmarked on the
  real `qwen3` file; real-file parity is approximate (`2.96e-2` of row max; top-1 and 4 greedy tokens equal), not
  CPU bit identity.
