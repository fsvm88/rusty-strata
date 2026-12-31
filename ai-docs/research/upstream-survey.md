# Upstream survey

Early survey of Niko1221/Strata (MIT) at `46c152a` (v0.2.7) and the local checkout `/var/lib/strata/strata` (older
revision `e8ca9af`). Sizes are `wc -l`, not code reading.

- About 280k lines of C++/CUDA/HIP/SYCL and Python; the engine, not the server, is the cost.
- `third_party/llama.cpp` and `ggml` supply the i-quant CPU kernels, which a Rust port reimplements (MIT; attribute).
- `docs/` holds design notes (VRAM elasticity, expert cache, KV prefetch, batched DMA) and `serve/` has tests usable as
  a behaviour spec.
- The server launches the engine as a separate binary (`engine/strata`).
- The README notes a Qwen Community License vector among bundled data files.
