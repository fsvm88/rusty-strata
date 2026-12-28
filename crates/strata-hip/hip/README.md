# Vendored HIP kernels (MIT)

- Copied from the MIT upstream Strata checkout (`src/kernels/cuda/`, `include/strata/kernels/`,
  `include/strata/hip_compat/`, `third_party/ggml/`), which derives the quantised matrix-vector kernels from
  ggml/llama.cpp (MIT):
  - **unchanged:** `s26_tsum.cuh`, `include/strata/kernels/dp4a.hpp`, `include/strata/kernels/q8_1_finite.hpp`,
    `include/strata/hip_compat/*` (upstream's HIP compatibility layer for the CUDA runtime API) and
    `ggml/ggml-common.h` (ggml's license is in `ggml/LICENSE`);
  - **modified here since the copy:** `native_mmvq.cu`, `iq_kernels.cu`, `include/strata/kernels/native_mmvq.hpp`,
    `include/strata/kernels/iq_kernels.hpp`, `include/strata/kernels/pdl.hpp` (the decode kernels added for the Qwen4
    work, among others; `git log` on each file lists the changes). They keep their upstream headers.
- Ours: `kernels.hip` (embedding gather, norms, rope, KV append, attention, routing, the exact matvecs and the later
  decode kernels; its exact paths reproduce ggml's arithmetic order, such as `ggml_v_expf`, which is why its header names
  the ggml authors), `blas.hip`, `include/strata/kernels/block_layout.h` and `include/strata/kernels/validate.h`.
- Upstream is MIT, Copyright (c) 2026 Niko1221 and the Strata contributors; llama.cpp is MIT, Copyright (c) 2023-2026
  The ggml authors. Both are listed in the repository's `THIRD_PARTY_NOTICES.md`.
- Build: `build.rs` compiles these with the ROCm `hipcc` for the local GPU arch (`STRATA_HIP_ARCH`, default discovered
  from `rocminfo`, fallback `gfx1201`). Without `hipcc` the crate builds a stub and every device call returns
  `HipError::Missing`.

## Argument validation (the C ABI's last gate)

Every `extern "C"` entry point validates its arguments before it launches anything or computes a size:
null pointers, counts and dimensions (`negative`, `zero` where the kernel divides by them), stride/offset relations,
block alignment (`n_in % 32`/`256`), known weight kinds and cache formats, and `size_t` overflow in products. The checks
live in `include/strata/kernels/validate.h` and return a stable code (not a `hipError_t`):

| code | class |
| ---- | ----- |
| 2001 | a required pointer is null |
| 2002 | a count or dimension must be at least 1 |
| 2003 | a count, offset or position must not be negative |
| 2004 | a value is outside its documented range |
| 2005 | a size or index computation overflows |
| 2006 | a stride does not cover its rows |
| 2007 | an unknown weight type, cache format or selector |
| 2008 | a row is not a whole number of quantization blocks |
| 2009 | the shape relation between arguments is broken |
| 2010 | an index or id is outside its table |
| 2011 | a byte count does not match the shape |

`strata_hip_error_string` returns the text for these codes, and the Rust `Hip` wrappers map `2001..=2011` to
`HipError::Invalid` with the operation name and the code, so a failure reads
`matvec_q8_0_rows: invalid argument: a stride does not cover its rows (code 2006)`: the operation and the class of
bad argument are both in the message.

## Non-finite values

A NaN or infinity in a model is a defect, and the kernels are written so that one bad value cannot silently become
NaN weights or a NaN layer output:

- The exact `k_router` and `k_route_ds2` exclude non-finite logits from the softmax (probability 0, never a NaN weight).
  Upstream's `native_router.cu` does the same with `-FLT_MAX`.
- `k_attention`, `k_attention_sink` and the split-attention kernels guard the reciprocal of an empty row and use a
  finite "no cells" sentinel (`-FLT_MAX / 2`, as upstream's `native_flash_attn.cu` does), so an empty or fully masked
  row writes zeros.
- MXFP4's E8M0 scale byte 255 is NaN by definition; `e8m0_bits` and the MXFP4 dequantisation map it to 0, so a corrupt
  block adds nothing instead of overflowing a row's dot product.
- At load, the Rust side scans every F32/F16/BF16 tensor up to 64 MiB (norms, biases, routers, sinks, small matrices)
  and the MXFP4 scale bytes of tensors in that same limit for non-finite values, refusing the file with the tensor name
  and the value. Larger matrices are covered by the runtime gate and the E8M0 rule instead.

Two diagnostics exist for pointer hunting (both slow, both in the `STRATA_*` registry of `strata-config`):
`STRATA_HIP_CHECK=1` reads back the gpt-oss prefill buffers and reports the first non-finite value with its index and
the largest magnitude seen; `STRATA_HIP_POISON=1` fills every fresh device allocation with 0xFF (NaN), so a kernel that
reads memory nobody wrote produces a visible value instead of the allocator's leftovers.

## Known leftovers

- The code without a caller was removed on 2026-12-27 (`ai-docs/research/refactor-survey.md`, section 12): the vendored grouped-expert path of `iq_kernels.cu`, the packed Q6_K/Q8_0 and interleaved
  forms of `native_mmvq.cu`, the branches for CUDA and gfx906 builds in both files, and `k_mla_attention` with some helpers of `kernels.hip`. Upstream still has the vendored parts.
- Every `STRATA_*` switch the C/C++ kernels read (`getenv`, `std::getenv` or the `env_on` helper) is registered in `strata-config/src/env.rs` with its default and meaning. The S13-R007 completeness test scans the `.rs` sources and the actual C/C++ `getenv`/`std::getenv`/`env_on` calls in `.hip`, `.cu`, `.cuh`, `.h` and `.hpp` files, skipping comments and string literals, so a new or removed kernel switch cannot drift out of the registry unnoticed.
