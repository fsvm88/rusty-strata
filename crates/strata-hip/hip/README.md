# Vendored HIP kernels (MIT)

- `native_mmvq.cu`, `iq_kernels.cu`, `s26_tsum.cuh`, `include/strata/kernels/*` and `ggml/ggml-common.h` are copied
  from the MIT upstream Strata checkout (`src/kernels/cuda/`, `include/strata/kernels/`, `third_party/ggml/`), which
  derives them from ggml/llama.cpp (MIT). They provide the quantised matrix-vector kernels (`native_*_f32`), including
  the Q8_1 activation quantiser.
- `include/strata/hip_compat/*` is upstream's HIP compatibility layer for the CUDA runtime API (MIT).
- `kernels.hip` is ours: embedding gather, RMS norm, QK norm, NEOK rope, KV append, decode attention, router
  softmax/top-k, SiLU, add/axpy and argmax for the first backend milestone.
- The upstream sources are unchanged except for paths (they keep their own headers). Upstream is MIT, Copyright (c)
  Niko1221 and contributors; llama.cpp is MIT, Copyright (c) 2023-2026 The ggml authors.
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
