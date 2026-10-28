# Upstream survey

Source: GitHub Niko1221/Strata @ 46c152a (v0.2.7, engine 0.1.52; README/AGENTS.md read) and the local checkout
/var/lib/strata/strata (older revision e8ca9af, source-install layout; no `apps/`, `strata_cli/`, `strata_control/`, `metal/`).
Sizes below are `wc -l` over file extensions, not code reading.

- LOC: cpp 162k, cu 33k, hpp 49k, h 8.7k, py 21k (src+include+serve+sycl). Largest: `src/kernels` 48k (122 files), `src/core` 21k, `src/program` 12k, `src/prefill` 10.5k.
- `third_party/llama.cpp` is 166 MB and `third_party/ggml` 140 KB: ggml supplies i-quant CPU kernels. A Rust port must reimplement these dequant/dot kernels from the GGUF spec/ggml behavior (MIT; attribute).
- `docs/` is rich design material (VRAM_ELASTIC, DISJOINT_EXPERT_CACHE, KV_PREFETCH, BATCHED_DMA, MESSAGE_BOUNDARY_CACHE, paper PDF): primary spec for Phase 5. Not yet read in depth.
- Server: `serve/server.py` 5.6k lines plus responses/mcp/structured/frontend; ~25 test files usable as behavior spec.
- Process model: `run-swift-iq2_xs.sh` launches `serve/server.py --engine strata --config <json> --port 8080`; engine is a separate binary (`engine/strata`). Protocol unverified.
- Key takeaway: the engine, not the server, is the cost. Everything hardware-specific is C++/CUDA/HIP/SYCL.
- Unknowns: engine IPC protocol, exact model architecture details (DeltaNet/attention layout for Qwen3.8-Flash-Next), license of bundled data files (README notes a Qwen Community License vector).
