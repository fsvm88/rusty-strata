# 0046: Ternary Bonsai on the wgpu (Vulkan) engine

Date:. Status: milestone 1 built (the `Q2_0` packing); `PTQ1_0` and `PQ2_0` open. Reverses the wgpu refusal of ADR 0045 for the dense `qwen35` family.

## Context

ADR 0045 made Ternary Bonsai 2.5 27B fast on the HIP engine and made the wgpu engine refuse Hadamard-folded files by name (a supported weight type would run without the transform and answer garbage). The user asked for the upstream techniques on HIP, Vulkan and GPU. The wgpu engine (`strata-gpu`, wgpu on Vulkan, RADV on the 9070 XT) is the Vulkan path; a separate native Vulkan backend would be a new subsystem and is not part of this decision.

## Decision

1. **The transform is a device kernel, bit-identical to the CPU engine** (`shaders/hadamard.wgsl`, `Ops::hadamard_site` / `Ops::hadamard`): one workgroup per block, the CPU's butterfly (stages of length 1, 2, 4, ..., `(a + c, a - c)`, then one multiplication by `1 / sqrt(block)` computed in f32 on the host), the sign multiply before it (the input transform `H (D x)`) or after it (the row inverse `D (H z)`), and the value-head reorder of `ssm_out`'s input. Test `tests/hadamard.rs` compares eight shapes bit for bit against a mirror of `fwht_blocks` (blocks 2 to 4096).
2. **Four sites per model, applied inside the layers' own graphs** (`HdPlan`, built once from the file and shared by every layer, ported from the HIP engine's `HdSites::load` with the same validation): the normed hidden state (read by q/k/v, `attn_qkv`/`attn_gate`, the FFN gate and up; `ssm_alpha`/`ssm_beta` keep the raw activation, as the format has it), the attention output, the delta net's gated output (with the reorder) and the FFN activation. `GatedAttention`, `DeltaMixer` and `MoeBlock` (dense form only) take them through `with_hadamard`; the dense FFN's fused SwiGLU-and-quantise splits into SwiGLU, transform, quantise when folded. The embedding rows and the head stay on the CPU engine, which applies its own transforms (the hybrid engine already puts them there), so they need no device code. Slot save and restore are unchanged.
3. **F32 `ssm_alpha`/`ssm_beta`** (Bonsai stores them F32) run as plain f32 dots without rounding the input (`MixerWeights::alpha_f32`), as the engine's F32 matrix does.
4. **The refusal narrows** to what is not built: folded MoE files and any other family still refuse by name; the dense `qwen35` family runs. The weight types `PTQ1_0` and `PQ2_0` still refuse by tensor type until their kinds exist (`Q2_0` is group 64 / ggml id 42 and already has its kind).

## Evidence (RADV on the RX 9070 XT, `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`)

- All 64 layers on the device (7.9 GB of weights), decode 14.2 tok/s on a 16-token prompt with the head on the CPU (74 ms per token of the head, 416 ms for 8 device steps of the layers).
- Hand-run test `tests/bonsai_real_gpu.rs` (teacher forced, 8 tokens, wgpu against `Qwen35Moe::forward`): worst relative logit difference 9.2e-3 of the largest logit, top-1 agreement 8/8. The device uses integer dot kernels with Q8_0 activations; the difference is the engines' rounding, the transform itself is exact.

## Not done

- `PTQ1_0` (Q8_0 activations, 28-byte blocks of 128 values, scale at byte 26, five trits per byte in three stages) and `PQ2_0` (Q8_K activations when the width is a multiple of 256, two 34-byte blocks as a 68-byte super-block) kinds for the matvec, the chunk path and the embedding gather, then the head on the device (74 ms per token on the CPU caps decode at about 14 tok/s whatever the layers do), prompt chunks, and speed work on RADV (WGSL has no matrix cores: expect far below HIP). The MTP draft head is not part of this decision (speculation is refused on the device, S19-R073).
- A hand-run comparison on the `PTQ1_0` and `PQ2_0` files once their kinds exist.

## What would invalidate it

A file where one activation is read by both folded and unfolded matrices (the validation refuses it), or a Vulkan driver whose workgroup memory is under 16 KB (block sizes up to 4096 need it; Bonsai's is 128).
