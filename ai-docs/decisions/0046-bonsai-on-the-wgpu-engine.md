# 0046: Ternary Bonsai on the wgpu (Vulkan) engine

Date:. Status: built for all three packings (`Q2_0`, `PQ2_0`, `PTQ1_0`); the head still runs on the CPU. Reverses the wgpu refusal of ADR 0045 for the dense `qwen35` family.

## Context

ADR 0045 made Ternary Bonsai 2.5 27B fast on the HIP engine and made the wgpu engine refuse Hadamard-folded files by name (a supported weight type would run without the transform and answer garbage). The user asked for the upstream techniques on HIP, Vulkan and GPU. The wgpu engine (`strata-gpu`, wgpu on Vulkan, RADV on the 9070 XT) is the Vulkan path; a separate native Vulkan backend would be a new subsystem and is not part of this decision.

## Decision

1. **The transform is a device kernel, bit-identical to the CPU engine** (`shaders/hadamard.wgsl`, `Ops::hadamard_site` / `Ops::hadamard`): one workgroup per block, the CPU's butterfly (stages of length 1, 2, 4, ..., `(a + c, a - c)`, then one multiplication by `1 / sqrt(block)` computed in f32 on the host), the sign multiply before it (the input transform `H (D x)`) or after it (the row inverse `D (H z)`), and the value-head reorder of `ssm_out`'s input. Test `tests/hadamard.rs` compares eight shapes bit for bit against a mirror of `fwht_blocks` (blocks 2 to 4096).
2. **Four sites per model, applied inside the layers' own graphs** (`HdPlan`, built once from the file and shared by every layer, ported from the HIP engine's `HdSites::load` with the same validation): the normed hidden state (read by q/k/v, `attn_qkv`/`attn_gate`, the FFN gate and up; `ssm_alpha`/`ssm_beta` keep the raw activation, as the format has it), the attention output, the delta net's gated output (with the reorder) and the FFN activation. `GatedAttention`, `DeltaMixer` and `MoeBlock` (dense form only) take them through `with_hadamard`; the dense FFN's fused SwiGLU-and-quantise splits into SwiGLU, transform, quantise when folded. The embedding rows and the head stay on the CPU engine, which applies its own transforms (the hybrid engine already puts them there), so they need no device code. Slot save and restore are unchanged.
3. **F32 `ssm_alpha`/`ssm_beta`** (Bonsai stores them F32) run as plain f32 dots without rounding the input (`MixerWeights::alpha_f32`), as the engine's F32 matrix does.
4. **The refusal narrows** to what is not built: folded MoE files and any other family still refuse by name; the dense `qwen35` family runs, in all three packings.
5. **Two new weight kinds** (`kq_pq2_0.wgsl`, `kq_ptq1_0.wgsl`, matvec and tiled chunk forms, in the shared `WeightKind` table). `PQ2_0` is modelled as one 68-byte block of 256 values (two 34-byte blocks) with the Q8_K activation the CPU reads for a row whose width is a multiple of 256; other widths are refused (every Bonsai width is a multiple of 256). `PTQ1_0` is a native kind (28-byte blocks of 128, Q8_0 activations, the trits decoded arithmetically from the file order), but the loaders repack a PTQ1_0 matrix to the `PQ2_0` layout at upload (`kquant::device_form`, one shared per-block conversion `strata_gguf::ptq1_0_block_as_pq2_0`, also used by the HIP engine; `STRATA_PTQ1_REPACK=0` keeps it native): the five-trits-per-byte decode costs several times a 2-bit kernel's arithmetic (RADV decode 2.9 tok/s native against 7.6 repacked, head on the CPU in both).

## Evidence (RADV on the RX 9070 XT, the three Ternary Bonsai 2.5 27B files)

- Real-file test `tests/bonsai_real_gpu.rs` (hand-run, teacher forced, 8 tokens, wgpu against `Qwen35Moe::forward`, all 64 layers on the device): worst relative logit difference 9.2e-3 (`Q2_0`), 9.4e-3 (`PQ2_0`), 9.0e-3 (`PTQ1_0`, repacked) of the largest logit, top-1 agreement 8/8 in each. The device uses integer dot kernels with quantised activations; the difference is the engines' rounding, the transform itself is exact (bit-identical kernel test).
- Synthetic folded dense `qwen35` (CI, `tests/hybrid35.rs`, the fixture with `prism.hadamard.*` metadata and the `ssm_out` reorder, F32 alpha and beta): worst relative logit difference 1.7e-7 over 12 tokens with all four layers on the device and 2.6e-7 with a CPU tail; the same test fails when the device skips the transforms. The fixture's random weights sometimes flip an activation's int8 rounding between engines that differ by one ulp upstream (about one seed in three, folded or not, 1e-3 of the logit scale: the seed sweep is in the test comment), so the test pins a seed. `tests/layer35.rs` configuration C covers F32 `ssm_alpha`/`ssm_beta` against the engine.
- The new kinds pass the shared per-kind tests (`tests/kquant.rs`: device kernels against the CPU scalar kernels, tiled forms bit-identical to the one-token forms).
- Speed on RADV (this card only, 256-token prompt, 32 tokens, the head on the CPU, prefill at the decode rate because the engine has no batched prompt path for this model): `Q2_0` 13.2 tok/s decode, `PQ2_0` 11.3, `PTQ1_0` 7.6 (repacked; the CPU head costs 39 ms per token for PTQ1_0 against 10 for PQ2_0). The HIP engine on the same card does 50+.

## Not done

- The head on the device (the CPU head is the largest single cost for `PTQ1_0`, 39 ms of 132 ms per token), prompt chunks and speed work on RADV (WGSL has no matrix cores: expect far below HIP), the MTP draft head (speculation is refused on the device, S19-R073), the embedding rows on the device (the hybrid engine reads them on the CPU).

## What would invalidate it

A file where one activation is read by both folded and unfolded matrices (the validation refuses it), or a Vulkan driver whose workgroup memory is under 16 KB (block sizes up to 4096 need it; Bonsai's is 128).
