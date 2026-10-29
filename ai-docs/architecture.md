# Architecture

## Upstream (surveyed, local checkout at /var/lib/strata/strata, see research/upstream-survey.md)

| Part | Upstream location | Lang | Size |
| --- | --- | --- | --- |
| Engine core (graph, layers, expert cache, MTP, sessions, conversation cache) | `src/core` | C++/CUDA | ~21k LOC |
| GPU/CPU kernels (gemv, router, rope, sampler, verify, expert groups) | `src/kernels` | CUDA/HIP/C++ | ~48k |
| Prefill pipeline | `src/prefill` | C++ | ~10k |
| "program" (largest single module) | `src/program` | C++ | ~12k |
| N-gram / prompt lookup, speculative | `src/ngram`, `src/spec` | C++ | ~1.7k |
| SYCL backend | `sycl/` | C++ | 227 files |
| ggml (i-quant dequant / CPU kernels) | `third_party/ggml`, `third_party/llama.cpp` (166 MB) | C | vendored |
| HTTP server, chat template, tool/MCP, responses API, structured output | `serve/` | Python | ~5.6k server.py + ~3k others |
| CLI/TUI/control (`strata launch/connect/status`) | `strata_cli/`, `strata_control/` | Python | not in local checkout; read on GitHub |
| Desktop app | `apps/desktop`, `apps/host` | Rust/TS | **out of scope (ADR 0003)** |

Server and engine talk over a subprocess boundary (the Python server spawns the engine, config in a JSON like
`strata-swift-iq2_xs.json`). Not yet verified in detail: the exact protocol. First task of Phase 1.

## Target (ASPIRATIONAL, nothing built)

Cargo workspace, crates added only when a phase touches them (no empty crates):

- `strata-gguf`: GGUF reader, tensor views, quant block layouts, dequant reference and integer dot kernels (scalar; AVX2 for every integer-kernel type and the f32 dot in `simd.rs`, the workspace's only SIMD module and one of the audited `unsafe` sites, ADR 0007).
- `strata-tok`: tokenizer + chat template (minijinja)
- `strata-engine`: model graph, KV/DeltaNet state, expert cache, sampling, MTP draft layer (`mtp`, the `Drafter` for speculative decoding); backend trait
- `strata-backend-cpu`, `strata-backend-hip` (FFI to HIP runtime): kernels behind the backend trait
- `strata-gpu` (**optional, spike, built**, ADR 0009): wgpu/WGSL compute kernels (Q8_0 and IQ2_S matvec, gated delta-net step) with Rust host code. No other crate depends on it; no model integration. Tests skip without a Vulkan adapter.
- `strata-server`: axum, OpenAI + Anthropic + Responses APIs, SSE, slots, Prometheus
- `strata-cli`: launch/status/stop/connect, later TUI (ratatui)
- `strata-conformance`: harness replaying prompts against upstream and us, comparing logits/tokens

The server talks to an `Engine` trait; tests use a scripted mock (as upstream's `MockEngine`). The shipped server never spawns the upstream engine (ADR 0003). Upstream's engine protocol (line-based stdin/stdout: `--serve`, commands like VRAM/STOP/SAVE/RESTORE/QUIT) is a *reference for the trait's semantics*, not something we must reproduce.
