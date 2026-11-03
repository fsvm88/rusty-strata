# Architecture

Status (crate map touched up): the crate map below is the **as-built** structure, checked against `Cargo.toml` and `crates/*/src`.
The "Target" section at the end was the original plan; it is kept, with each item marked built, partial or not built.

## Current crate map (as built)

Workspace members (`Cargo.toml`): 8 crates plus `xtask` (spec-coverage and helper tasks).

| Crate | Role | Status |
| --- | --- | --- |
| `strata-gguf` | GGUF reader and writer, split sets, quant block formats and dequant, integer dot kernels (`vecdot`), AVX2 kernels (`simd`, the only SIMD module, ADR 0007) | implemented (S01, S11 kernels) |
| `strata-tok` | byte-level BPE (`gpt2`, pre-tokenizers `qwen35`/`qwen2`/`llama-bpe`), SentencePiece (`spm.rs`, `llama` model), special tokens | implemented (S02) |
| `strata-template` | chat template rendering (minijinja, S03) | implemented |
| `strata-engine` | reference CPU engine: `qwen35moe`, `qwen4exp` (`model4`, QSA in `qsa`, PLE), `qwen3moe`, `qwen2moe`, `mixtral` (architectures in `arch`), attention, DeltaNet (`deltanet`), MoE (`moe`), expert plan (`expert_plan`), MTP draft layer (`mtp`, `Drafter` in `speculate`), prompt-lookup speculation, prefix cache, slot file, RoPE variants, sampler, thread pool config | implemented for the listed architectures; expert cache not built; the device backends live in strata-gpu and strata-hip |
| `strata-config` | typed TOML config, validation, comment-preserving edit, env and `--set` handling | config part implemented (S13) |
| `strata-server` | axum HTTP server: OpenAI Chat, Anthropic Messages, Responses, tool calls, structured output, slots, metrics, security guard, request logs. `Engine` trait (`engine.rs`) with `MockEngine` for tests and `CpuEngine` (`cpu.rs`) for the real engine. Engine choice at start (`device.rs`: `--device cpu\|gpu\|auto\|hip`, typed refusals; always built). `GpuBackedEngine` (`gpu.rs`, feature `gpu`, S19-R072): the device engine for plain generation, built on `HybridEngine`, `Hybrid4Engine` or `Hybrid35Engine` of strata-gpu (qwen4exp also run on a real file, S19-R096); `HipEngine` (`hip.rs`, feature `hip`, ADR 0019): a whole qwen3moe on the AMD device | implemented for the subsets in the specs (S12); device engine G5 partial (S19-R068..R074); HIP first slice (S11-R013) |
| `strata-cli` | `strata` binary: serve, launch, doctor, models, connect, config import/env, `monitor` (S14-R016..R018) and `mcp` (S22). Features `gpu` and `hip` (both off by default) turn on the wgpu and HIP engines (`strata-server/gpu`, `strata-server/hip`); the default binary has neither | partial (S14) |
| `strata-hip` | **optional native AMD backend** (ADR 0019, S11-R013): HIP/ROCm 7.2, gfx1201. Device/stream/buffer wrappers over the HIP runtime; the upstream MIT quantised matvec kernels (`hip/native_mmvq.cu`, `iq_kernels.cu`, `hip_compat`); our graph kernels (`hip/kernels.hip`: embedding gather, RMS norm, QK norm + NEOX rope, KV append, decode attention, router, SiLU, exact F32/F16/BF16/Q8_0 matvecs, argmax); all five architecture loaders, whole-model forwards and layer split (rest + head on the CPU; quantised embedding rows dequantised on the host). Whole-model Q8_0 is bit-identical to the CPU engine on the synthetic fixture; under a 6 GB budget the real 30B Q4_K file runs 15 of 48 layers, Qwen1.5-MoE 24 of 24, Mixtral 11 of 32, Qwen3.6-35B IQ2_M 21 of 40 and Swift IQ2_XS 7 of 48, all top-1 5/5. The K-quants Q2_K..Q6_K and IQ2_XXS/IQ3_XXS/IQ2_S/IQ3_S/IQ1_M use the exact CPU Q8_K/block-sum path; IQ4_NL/IQ4_XS/Q2_0 use the native kernels. `qwen4exp` runs its PLE block, hyper-connection head, QSA indexer kernels (projections, pooling, norm/rope, block scores) and masked attention on the device; the top-k cell choice is the shared engine `selection` over the downloaded scores. Only `strata-server` (feature `hip`) depends on it; without `hipcc` the build is a stub. Tests skip without an AMD device. | first slice: all five architectures, one sequence, layer split or per-layer plan, f32 KV; qwen4exp QSA top-k on the host over device scores; prefill, speculation, slots and prefix cache are not ported |
| `strata-gpu` | **optional, not a backend** (ADR 0009, S19): wgpu 30 / WGSL compute shaders. Spike kernels (Q8_0 and IQ2_S matvec, gated delta-net step), the G1 device graph (`Graph`, `Ops`, `DenseLayer`: one dense qwen3moe-style layer, Q8_0 activation quantisation on the device, device f32 KV cache, one submission per token), the G2 MoE layer, the G2b integer kernels for all twelve weight types with a CPU integer kernel (`WeightKind`; Q8_K and Q8_0 activations quantised on the device), and the G2c/G3a stack: N dense or MoE layers with a head and a device argmax in one submission per token, typed errors and device-loss state, a shared arena; and the G3b loader and `GpuEngine` (`model.rs`, `engine.rs`): a qwen3moe, qwen2moe or mixtral GGUF file mapped to device kinds (F32 and the twelve integer kinds), the embedding gathered on the device (every kind with a CPU row dequantiser: F32, F16, BF16, Q8_0, the K-quants Q4_K, Q5_K, Q6_K (S19-R075) and the remaining IQ/Q2_0 kinds (S19-R100)), a tied head (every kind with a device matvec, S19-R077), a budget check before upload, one submission per greedy token. From G6 on it also holds the qwen4exp/qwen35moe device blocks (`delta`, `gattn`, `hc`, `ple`, `moe_block`, `layer4`, `layer35`) and the hybrid engines (`engine4`, `engine35`, S19-R084..R099). Only `strata-server` (feature `gpu`) depends on it. Tests skip without a Vulkan adapter. | G1, G2, G2b, G2c/G3a and G3b tested against the CPU engine (teacher-forced parity, synthetic files only); not a backend |

Dependency edges (from the `Cargo.toml` files): `strata-gguf` depends on nothing in the workspace; `strata-engine`, `strata-tok` and `strata-template` depend on `strata-gguf`; `strata-server` depends on `strata-config`, `strata-engine`, `strata-gguf`, `strata-template` and `strata-tok`; `strata-cli` depends on all of those plus `strata-server`; `strata-gpu` and `strata-hip` depend on `strata-engine` and `strata-gguf`. The only crate that depends on them is `strata-server`, as optional dependencies of its `gpu` and `hip` features, which `strata-cli` forwards as its own. The default build of both has neither wgpu nor ROCm (checked with `cargo tree`).

Engine boundary: the server talks to the `Engine` trait, so tests run against `MockEngine` and the real model runs through `CpuEngine`. With `--device gpu|auto` the server can run `GpuBackedEngine` instead, for `qwen3moe`, `qwen2moe`, `mixtral`, `qwen4exp` and `qwen35moe` (S19-R070, R095, R099); the choice is made once at start (`device::choose`, ADR 0015). There is no separate backend trait; the CPU kernels live inside `strata-engine` and `strata-gguf`.

## Observability (as built, ADR 0020, S23)

- **Logging init:** `strata-server/src/logging.rs` (`build`/`init`, `LogConfig::from_config`, `LogGuard`), called by `strata serve` and `strata launch` in `strata-cli`. The only `tracing-subscriber` user; the `tracing` facade is in `strata-server`, `strata-gpu` and `strata-cli`.
- **Spans and events:** `load{model}` (`strata::load`), `request{request_id,path,model}` (`strata::request`, entered on the generation worker in `strata-server/src/lib.rs`), `prefill`/`decode` (`strata::engine`) in `cpu.rs`, `gpu.rs` and `hip.rs`; `strata::http` in the router guard; `strata::device` and `strata::cache` in the device and cache paths.
- **Step stats:** `StepStats`, `Phase`, `Timed` and `LoadInfo` in `strata-server/src/engine.rs`, carried in `GenStats.steps`. The engine crates (`strata-engine`, `strata-gguf`, `strata-tok`) have no tracing and no timers; the CPU engine is timed only as a whole call.
- **Metrics:** `strata-server/src/metrics.rs` renders `/metrics` by hand (the vLLM-named series and the `strata:` families, with the histogram buckets); the state lives in its `Metrics` struct.
- **Per-request records:** `strata-server/src/request_log.rs` (`[metrics] file`): a bounded queue and one writer thread, off the request path; `Metrics::end` submits the record.
- **Config:** `[log]` and `[metrics]` in `strata-config/src/lib.rs`. Series that are not wired yet are listed in S23-R018.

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

(Status note: the Rust port does not spawn an upstream engine; see ADR 0003. The upstream protocol remains a reference only.)

## Target (original plan; each item marked with its status today)

The original target list. Items marked **not built** have no code; **partial** means a subset exists.

- `strata-gguf`: GGUF reader, tensor views, quant block layouts, dequant reference and integer dot kernels (scalar; AVX2 for every integer-kernel type and the f32 dot in `simd.rs`, the workspace's only SIMD module and one of the audited `unsafe` sites, ADR 0007). **Built.**
- `strata-tok`: tokenizer + chat template (minijinja). Tokenizer **built**; chat template lives in `strata-template`.
- `strata-engine`: model graph, KV/DeltaNet state, expert cache, sampling, MTP draft layer (`mtp`, the `Drafter` for speculative decoding); backend trait. Model graph, DeltaNet, sampling, MTP draft layer **built**; **expert cache not built** (S08 planner tested, not wired); **backend trait not built** (no trait; CPU code is inline).
- `strata-backend-cpu`, `strata-backend-hip` (FFI to HIP runtime): kernels behind the backend trait. **Not built.** The CPU path is inside `strata-engine`; HIP is not started.
- `strata-gpu` (**optional, built**, ADR 0009, spec S19): wgpu/WGSL compute kernels with Rust host code. Modules: `gpu` (device, buffers, readback), `matvec` and `gdn` (spike kernels, one call per submission), `graph` (`Step`, `Graph`: one token's dispatches in one compute pass and one submission; `Timer` for GPU time), `ops` (G1 and G2 op pipelines and host runners for the per-op tests), `attn` (the attention half of a layer, shared by both layer types), `layer` (`DenseLayer`, `LayerShape`, `LayerWeights`, `LayerTrace`), `moe_layer` (`MoeLayer`, `MoeShape`, `MoeLayerWeights`, `RouterType`: one MoE layer, G2), `kquant` (`WeightKind`, `ActKind`, `Table`, `KTables`, `LayerKinds`, `MoeKinds`, the integer-kernel pipelines; kernel items in `shaders/kq_*.wgsl`, the shared template in `kquant_main.wgsl`), `scratch` (the shared activation arena of a graph, S19-R039, and the quantised copies of each input in both activation types), `stack` (`Stack`, `StackLayer`, `Head`, `TokenOut`: N layers, the final norm, the head and the greedy argmax in one submission, S19-R041..R043), `gpu` also holds `GpuError` (typed errors, error scopes, device-loss state, S19-R035..R038), and `graph` has `Copy` nodes between passes for the test traces. Not done on the device: split-KV attention and a real driver device-loss test. Every weight type that has a CPU integer kernel is on the device (G2b). Shaders in `src/shaders/`. `strata-server` (feature `gpu`) depends on it as the device engine behind the `Engine` trait (`--device gpu|auto`, ADR 0015); there is still no separate `Backend` trait. Tests skip without a Vulkan adapter. *(Update: since this bullet was written, the model-file loader (G3b), prefill (chunked and tiled, S19-R106..R108), sampling beyond greedy through the server's decode loop, the layer-split residency with a CPU fallback (G3c, S19-R060..R067), slot files and prefix reuse were built; see the crate map and README.)*
- `strata-server`: axum, OpenAI + Anthropic + Responses APIs, SSE, slots, Prometheus. **Built** for the subsets in S12a-S12h. *(the MCP client hub (S12g) was built, an opt-in chat feature; ADR 0006 is amended, not withdrawn.)*
- `strata-cli`: launch/status/stop/connect, later TUI (ratatui). **Partial**: launch/status/stop and connect exist; *(the `strata monitor` TUI exists, S14-R016..R018; ratatui is used.)*
- `strata-conformance`: harness replaying prompts against upstream and us, comparing logits/tokens. **Not built as a crate.** The equivalent is the llama.cpp oracle harness in `tools/oracle/` and the committed fixtures in `testdata/oracle/`; the upstream-service oracle (ADR 0005, second oracle) is not built.
- `strata-config`: not in the original target list; **built** (S13 config part).
- `strata-template`: not in the original target list; **built** (S03).

The server talks to an `Engine` trait; tests use a scripted mock (as upstream's `MockEngine`). The shipped server never spawns the upstream engine (ADR 0003). Upstream's engine protocol (line-based stdin/stdout: `--serve`, commands like VRAM/STOP/SAVE/RESTORE/QUIT) is a *reference for the trait's semantics*, not something we must reproduce.
