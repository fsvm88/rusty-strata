# `gpt-oss` on the native Vulkan engine (queue item 9)

Status: **done on synthetic files 2026-12-29** (F32 and MXFP4 experts); the real `gpt-oss-20b-MXFP4.gguf` file
has been fetched to `/var/lib/strata/Strata-data/models/gpt-oss-20b/`, and real-file parity/speed is the next
gate (the server tokenizer's gpt-4o pre-tokenizer is not built, S17e-R012, so real-file work is engine-level or
needs that pre-tokenizer).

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

## Open

- Real-file `gpt-oss-20b-MXFP4.gguf` parity/speed (file now fetched; engine-level run not yet done; server tokenizer
  needs the gpt-4o pre-tokenizer not built, S17e-R012).
- f32 KV only; resident experts with no cache; no device mark/rewind (lookup drafts use slot snapshots).
- Router uses the shared `route_fast`/`route_t` softmax-all + top-k + renormalise order; parity on the real file is
  the check for whether a gpt-oss-specific selected-only softmax kernel is needed.
