# `gpt-oss` on the native Vulkan engine (queue item 9)

Status: **done on synthetic files 2026-12-29** (F32 and MXFP4 experts) and **real-file engine parity/speed run
on `gpt-oss-20b-MXFP4.gguf` 2026-12-29** (24 layers, width 2880, 64 query / 8 KV heads of 64, 32 experts top-4,
window 128; file at `/var/lib/strata/Strata-data/models/gpt-oss-20b/`). RoPE scaling in the real file is now
handled through `rope_pair_cos_sin`; the server tokenizer's gpt-4o pre-tokenizer is still not built (S17e-R012),
so the real-file run is engine-level, and Vulkan decode is ~30 tok/s against HIP's ~77-100+ tok/s (speed gap
open).

## What differs from the earlier MoE engines

`gpt-oss` has optional Q/K/V biases plus a required `attn_output.bias`, a per-head attention sink logit
(`attn_sinks.weight`), a sliding window on every other layer (`attention.sliding_window_pattern`, default 2;
`attention.sliding_window` cells; CPU rule `p - p0 < n_swa`), NEOX RoPE without QK-norm, a post-attention RMS
norm (`post_attention_norm.weight`), a biased router (`ffn_gate_inp.bias`), per-expert gate/up/down biases and
the clipped `swiglu_oai` activation (`alpha=1.702`, `limit=7.0`), and MXFP4 experts in the real file (17-byte
GGUF blocks: one E8M0 scale byte + 16 nibble bytes per 32 values).

## What was built

- **Engine (`crates/strata-vulkan/src/gptoss.rs`, `GptOssVk`):** load `GptOss::load`; F32/F16/BF16 and the existing
  quantised matrix kinds for non-expert matrices, F32 router (with `router_b` added before routing), optional QKV
  biases, required output bias, per-head sinks and per-expert expert-major gate/up/down biases; dense SwiGLU experts
  F32/F16/BF16/Q8_0/K-quants, or native MXFP4 experts; 64-token chunk prefill and one-token decode on the shared
  layer path; `expert_weights_scale` 0/1 accepted and other values refused; non-none RoPE scaling and foreign
  architectures refused; untied `output.weight` required.
- **New rust-gpu kernels (`shaders/rust/src/gptoss.rs`):**
  - `attention_sink_window`: causal GQA over the f32 KV cache with the sink logit included in the softmax
    denominator (zero-value entry) and an optional sliding window (`window > 0`, full attention uses 0); one
    workgroup per (head, token), 256 threads, shared query/score/row reduction arrays.
  - `swiglu_oai`: the clipped `x * sigmoid(1.702*x) * (y+1)` activation.
  - `bias::add_bias_rows_at` (in `bias.rs`): adds a bias slice at an expert offset for per-expert gate/up/down
    biases.
  Both new `Pipes` kernels are optional (`gptoss_attention` when attention is built; `swiglu_oai` and the
  integer-dot `expert_mxfp4` pipeline when MoE is built).
- **MXFP4 experts:** repacked at load from 17-byte GGUF blocks to the 20-byte packed form read by the existing
  GLSL integer-dot `expert_mxfp4` kernel (named integer-dot exception, ADR 0061): f32 bits of the E8M0-half scale,
  then 16 nibble bytes per 32-value block; activations quantised with `q8k::quant_q8_0`; one item table
  `(expert id, row-in-group)` uploaded before recording (`Bind::range` slices it per expert group) so gate/up/down
  dispatches read the correct expert.
- **Slots/state/server:** `state`/`install_state`/`slot_bytes`/`load_slot` use CPU `SeqState` and
  `Slot::encode_gptoss` / `into_gptoss` (attention-only KV); `VulkanModel::GptOss(Box<GptOssVk<'static>>)` serves
  `Arch::GptOss` with f32 KV only, lazy load, slots/sessions/lookup snapshots (`mark` false), typed context overflow;
  `device_select` accepts `gpt-oss` on Vulkan with f32 KV only and keeps wgpu's refusal; the old `auto` test now
  expects Vulkan skipped (NoAdapter) then wgpu's architecture refusal as the final CPU fallback reason.
- **Docs/queue:** queue row 9, README index and architecture summary updated.

## Evidence (synthetic `tiny_gptoss_opts`, seed 11, 4 layers, width 64, 4 query / 2 kv heads, window 4 on layers
0 and 2, sinks/biases, 8 experts top-2)

- `cargo test -p strata-vulkan --lib gptoss::tests`: **7 passed**
  - F32 decode 4 tokens vs CPU worst rel **7.39e-6**, top-1 equal; reset reproduces token 0
  - MXFP4 decode vs CPU across seeds 7/11/13/42 worst rel **1.01e-6** (seed 11) / all <2e-5, top-1 equal; MXFP4
    prefill vs CPU <2e-4
  - F32 3-token prefill/slot round-trip (device -> CPU `into_gptoss`, restored next token, CPU slot on device),
    66-token multi-chunk prefill <2e-4
  - Bad tokens/context/empty-prefill refusals, untied-output requirement, foreign-architecture refusal
- `cargo test -p strata-server --features vulkan --test vulkan_gptoss`: **6 passed** (MXFP4 synthetic file: greedy
  tokens equal CPU engine with 4 device layers, typed context overflow, lazy load, slot save/restore/resave, repeat
  prompt session reuse, lookup drafts keep text)
- `device_select`: **34 passed** with the Vulkan feature, including gpt-oss acceptance with f32 KV and
  f16/int8/q4_0/k8v4 refusals
- clippy lib (panic policy) and all-targets clean for both crates; fmt clean
- full `scripts/ci.sh` green after the item-9 commit plus `bcc66cef` (the no-Vulkan-feature fix in the
  `device_select` test): **594 s, 2,868 default tests passed (194 skipped), 1,072 device tests passed (8 skipped),
  760/780 requirements**.

## Real-file evidence (`gpt-oss-20b-MXFP4.gguf`, 12,109,566,624 bytes, seed prompt `[760, 6511, 314, 9338, 369]`)

- `crates/strata-vulkan/tests/gptoss_real.rs` (`--ignored`, `--release`): `gptoss_real_matches_cpu_and_measures`
  - Vulkan open 8.69 s; 5-token prefill vs CPU last logits: **rel 2.820e-2 of the row max** (real-file float-order
    noise floor on this model not separately measured), **top-1 equal** (`13`), 4 greedy continuation tokens equal
    between CPU and Vulkan; Vulkan prefill 84.3 ms (59.3 tok/s) vs CPU 279.6 ms (17.9 tok/s)
  - `gptoss_real_decode_speed`, 300-token workload (~10 s) repeated 3x after 8-token warmup at context 916, f32 KV:
    **10.02 / 9.61 / 9.91 s = 29.93 / 31.21 / 30.26 tok/s** (33.41 / 32.04 / 33.05 ms/token); open 9.08 s in
    that run. HIP's fast-mode gpt-oss-20b reference is ~77-124 tok/s depending on context (ADR 0031/0032), so the
    Vulkan decode speed gap is open (one-workgroup-per-head/token attention, per-expert group launches and host
    item-table setup are the visible levers; unprofiled).
- Synthetic evidence above remains valid after adding `rope_pair_cos_sin` support for the real file's RoPE scaling;
  focused gptoss lib 7 / server 6 tests and clippy re-run after that change. Full `scripts/ci.sh` green after the
  real-file follow-up commit (`c424606a`): **548 s, 2,868 default tests passed (196 skipped), 1,072 device tests
  passed (8 skipped), 760/780 requirements**.

## Open

- Vulkan real-file decode speed (~54 tok/s after the MXFP4 fast path vs HIP ~77-124 tok/s) and prefill speed on long prompts; resident
  experts with no cache; server real-file requests need the gpt-4o pre-tokenizer (S17e-R012).
- f32 KV only; no device mark/rewind (lookup drafts use slot snapshots).
- Router uses the shared `route_fast`/`route_t` softmax-all + top-k + renormalise order; the real-file logits are
  within 2.82e-2 of the CPU row max with equal top-1/greedy tokens, not a CPU bit-identity check.


## MXFP4 decode fast path (2026-12-29, perf pass)

The old `step` called `forward_chunk(..., 1)` per layer: each layer uploaded the hidden vector, recorded attention and
the router, submitted and downloaded the route ids, recorded the grouped MXFP4 experts, submitted again, and downloaded
the output for the next layer (two submissions plus uploads/downloads per layer, ~100 host-device fences per token).

The new all-MXFP4 decode path (`GptOssVk::step_fast_mx`, used when every layer has MXFP4 experts; prefill and dense
models keep the existing chunk path) records the whole token (all layers and the head) in one command buffer:

- `expert_mxfp4_ids.comp` (new GLSL integer-dot kernel) reads each slot's expert id from the device `route_ids` buffer
  (instead of a host-built item table); gate/up share the token's quantised activation, down reads the per-slot
  quantised activation. `gptoss::expert_bias_ids` (new rust-gpu kernel) adds the per-slot gate/up/down biases from the
  same device ids. One dispatch computes all `k` slots of each projection.
- The hidden vector moves between layers with `copy_range` device-to-device (with barriers), route ids never leave the
  device, and the embedding upload / logits readback use persistent mapped `HostBuffer`s. One submit and one host
  readback per token (plus the mapped host writes).

Evidence (2026-12-29):

- `cargo test -p strata-vulkan --lib gptoss`: **7 passed** after the change (MXFP4 synthetic decode now runs the fast
  path; CPU worst rel 1.01e-6 seed 11 / <2e-5 all seeds, prefill/slots/F32/refusals unchanged). The fast path's
  first-layer output was checked bit-identical to the old per-layer path (`rel 0e0`) before removing the debug probe.
- Real `gpt-oss-20b-MXFP4.gguf`: parity unchanged (**rel 2.820e-2**, top-1 `13`, 4 greedy continuation tokens equal;
  prefill 85.5 ms vs CPU 265.2 ms). `gptoss_real_decode_speed` at 300 tokens x3 (context 916, f32 KV):
  **5.558 / 5.649 / 5.524 s = 53.98 / 53.11 / 54.31 tok/s (18.53 / 18.83 / 18.41 ms/token)**, from
  **29.93 / 31.21 / 30.26 tok/s (33.4 / 32.0 / 33.0 ms/token)**, a **1.75-1.77x** decode speedup. HIP's fast-mode
  reference (~77-124 tok/s) is still higher; the remaining gap is unprofiled (attention kernel, per-layer dispatch
  count/record overhead, resident-weight reads). Prefill speed on long prompts is unchanged. Full `scripts/ci.sh`
  green on `77420e0a`: **536 s, 2,902 default passed (1 slow, 206 skipped), 1,117 device passed (8 skipped),
  760/780 requirements**.
