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
