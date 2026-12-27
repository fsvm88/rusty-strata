# Vision

Upstream Strata runs very large MoE models (Qwen3.8-Flash-Next, DeepSeek V4.1-Flash, Qwen3.6-35B-A3B) on consumer
GPUs by keeping hot experts in VRAM, all experts pinned in RAM (CPU computes the rest in place), and using MTP
speculative decoding. It ships as an engine (C++/CUDA/HIP/SYCL/Metal), a Python OpenAI/Anthropic-compatible server,
and a `strata` CLI/TUI (plus a desktop app, which we drop).

**Goal:** the same product with all our own code in Rust, behaviorally compatible where it matters (API, config,
GGUF packs), verified against upstream as an oracle.

**Non-goals (for now):** new model families, beating upstream's speed before matching correctness, Metal/SYCL/Windows
parity, the desktop app (dropped, ADR 0003), being a drop-in for upstream's Python internals.

**Primary target hardware:** testbox (RX 9070 XT, HIP, Linux, 50 GB RAM budget), which ran Swift 1.5 IQ2_XS
under upstream when this was written. Since then its `strata.service` runs this repository's binary with Qwen4-35B-A3B.

**Honest caveat:** upstream's engine is ~250k lines of C++/CUDA tuned over many releases and reuses ggml's i-quant
kernels. A Rust engine that matches its speed is a multi-month research effort; correctness first, speed later.

**Scope update (ADR 0003):** no runtime dependency on upstream's engine; any MoE model eventually; first target Swift 1.5 IQ2_XS (`qwen4exp`).
