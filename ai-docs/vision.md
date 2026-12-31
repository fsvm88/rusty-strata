# Vision

Upstream [Strata](https://github.com/Niko1221/Strata) runs very large MoE models on consumer GPUs: hot experts in VRAM,
the rest in RAM, with speculative decoding, an OpenAI/Anthropic-compatible server and a `strata` CLI.

**Goal:** the same product with all our own code in Rust, behaviourally compatible where it matters (API, config, GGUF
files), for any MoE model, with no runtime dependency on upstream (ADR 0003). Correctness comes first, speed second.

**Non-goals:** the desktop app (ADR 0003), Metal/SYCL/CUDA/HIP backends (the GPU path is Vulkan only, ADR 0061),
Windows parity, being a drop-in for upstream's Python internals, vision input for now (ADR 0023).

**Target hardware:** testbox (Linux, RX 9070 XT 16 GB, 62 GB RAM). `strata.service` there runs this repository's binary.
