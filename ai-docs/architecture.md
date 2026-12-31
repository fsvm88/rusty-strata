# Architecture

Status (retirement touched up 2026-12-31, ADR 0061): the crate map below is the **as-built** structure, checked against `Cargo.toml` and `crates/*/src`. The GPU paths are CPU + Vulkan only; the HIP and wgpu backends were deleted.
The "Target" section at the end was the original plan; it is kept, with each item marked built, partial or not built and the retired items noted.

## Current crate map (as built)

Workspace members (`Cargo.toml`): 10 crates plus `xtask` (spec-coverage and helper tasks).

| Crate | Role | Status |
| --- | --- | --- |
| `strata-gguf` | GGUF reader and writer, split sets, quant block formats and dequant, integer dot kernels (`vecdot`), AVX2 kernels (`simd`, the only SIMD module, ADR 0007) | implemented (S01, S11 kernels) |
| `strata-reference` | pure, deterministic reference kernels (ops, activation quantisers, KV stores, RoPE, sampler, router top-k, QSA selection, `testgen`); no device, no rayon, no model loader. `strata-engine` re-exports its modules under their historical paths; the device test binaries use it directly | implemented; property/differential tests in the crate, and the device tests call it as the oracle |
| `strata-tok` | byte-level BPE (`gpt2`, pre-tokenizers `qwen35`/`qwen2`/`llama-bpe`), SentencePiece (`spm.rs`, `llama` model), special tokens; the pre-tokenizers of the later families are in `registry.rs` | implemented (S02) |
| `strata-template` | chat template rendering (minijinja, S03) | implemented |
| `strata-engine` | reference CPU engine: `qwen35moe` and dense `qwen35`, `qwen4exp` (`model4`, QSA in `qsa`, PLE), `qwen3moe` and dense `qwen3`, `qwen2moe`, `mixtral`, `gpt-oss`, `deepseek2`/`32`/`4`/`41`, `bailingmoe3`, `granitehybrid`, `nemotron_h_moe`, `lfm2moe`, `gemma4`, `nemochonk` (architectures in `arch`), attention, DeltaNet (`deltanet`), MoE (`moe`: routing, the sum of the selected experts, SwiGLU with a shared expert, used by every MoE family but `nemochonk`), the hybrids' attention (`gqa`), expert plan (`expert_plan`), MTP draft layer (`mtp`, `Drafter` in `speculate`), prompt-lookup speculation, prefix cache, slot file, RoPE variants, sampler, thread pool config | implemented for the listed architectures; the engine holds only the planner (`expert_plan`: placement, `plan_swaps`); the device expert caches live in `strata-vulkan` |
| `strata-config` | typed TOML config, validation, comment-preserving edit, env and `--set` handling | config part implemented (S13) |
| `strata-server` | axum HTTP server: OpenAI Chat, Anthropic Messages, Responses, tool calls, structured output, slots, metrics, security guard, request logs. `Engine` trait (`engine.rs`) with `MockEngine` for tests and `CpuEngine` (`cpu.rs`) for the real engine; it holds every family except `qwen4exp` as a `dyn SeqLm` (`strata-engine/src/seq_lm.rs`). Engine choice at start (`device.rs`: `--device cpu\|auto\|vulkan`, typed refusals, always built). `VulkanBackedEngine` (`vulkan.rs`, feature `vulkan`, ADR 0047/0061) runs every Vulkan architecture on the shared `DeviceSeq` request path (`device_seq.rs`, ADR 0026 stage 3); `--device auto` tries Vulkan then the CPU engine (S19-R117). For `nemochonk` the device path is an offload under `CpuEngine` (`offload_device.rs`): `CpuEngine` itself tries Vulkan at each load and serves on the CPU when it does not take the model (S27-R011). `offload_profile.rs` validates STRP/STRC warm profiles before device allocation and, when saving is opted in, records stable block/expert routes and writes them at request boundaries and on drop (S27-R027). The VRAM governor's sizing, settle and between-requests policy (`Governor`) are the pure `vram_governor.rs` (ADR 0056); `vulkan.rs` measures the card and applies them with the in-place expert-cache resize (the load's warm-up and settle, `governor_tick` from the `admin.rs` sampler thread, and the in-request guard on `VkSeq`). The same file has `StoreGuard` (S27-R025), with which `CpuEngine::governor_tick` drops `nemochonk`'s expert store between requests and lets it come back, and `StoreWatch` (`cpu.rs`) drops it between two passes of a request. The size of that store (`device.expert_cache_mib`: unset is automatic, 0 is none) is resolved once, as `StoreAsk` in `offload_device.rs` | implemented for the subsets in the specs (S12); device engine G5 partial (S19-R068..R074); Vulkan only since ADR 0061 |
| `strata-cli` | `strata` binary: serve, launch, doctor, models, connect, config import/env, `monitor` (S14-R016..R018), `bench`, `tune` and `update` (S14-R019..R025; modules `bench.rs` (in-process timing of the CPU engine), `tune.rs` (child `bench` processes, print-only) and `update.rs` (installs a local release tarball)) and `mcp` (S22). Feature `vulkan` (off by default) turns on the Vulkan engine (the feature of the same name in `strata-server`); the default binary has none | partial (S14) |
| `strata-vulkan` | **optional native Vulkan backend, the sole GPU backend** (ADR 0047, ADR 0061): ash host layer, rust-gpu Rust shaders and the named GLSL exceptions (integer dot product), the dense Hadamard-folded `qwen35`/Ternary Bonsai engine (`VkBonsai`) and the `nemochonk` `Q8_0` matvec offload with an expert store; every other architecture ported in `research/vulkan-port-queue.md`: `Qwen4Vk` (`qwen4.rs`, expert slot pool, host LRU, VRAM governor, adaptive/profile pass, MTP, CPU-order placement-invariant production decode), `Qwen35Vk`, `Qwen3Vk`, `Qwen2Vk`, `MixtralVk`, `GptOssVk`, `Deepseek2Vk`, host-stateful `Deepseek4Vk`/`Deepseek41Vk`, `Gemma4Vk`, `NemotronVk`, `Lfm2Vk`, `GraniteVk` and `BailingVk`; server wiring in `strata-server/src/vulkan.rs` (`VulkanModel`, feature `vulkan`), shared `DeviceSeq` request path, KV formats f32/f16/int8/q4_0/k8v4 for Qwen4/Bonsai and f32 for the other families | built; evidence, real-file gates and open limits per item are in `research/vulkan-port-queue.md` and the per-port notes |
| `strata-testkit` | shared test helpers (synthetic models and fixtures for the other crates' tests) | test support only |

Dependency edges (from the `Cargo.toml` files): `strata-gguf` depends on nothing in the workspace; `strata-reference` depends only on `strata-gguf`; `strata-engine` depends on `strata-reference`, `strata-gguf`, `rayon` and `sha2`; `strata-tok` and `strata-template` depend on `strata-gguf`; `strata-server` depends on `strata-config`, `strata-engine`, `strata-gguf`, `strata-template` and `strata-tok`; `strata-cli` depends on all of those plus `strata-server`; `strata-vulkan` depends on `strata-engine` and `strata-gguf`; `strata-testkit` (on `strata-engine` and `strata-gguf`) is a dev-dependency only. The only crate that depends on `strata-vulkan` is `strata-server`, as an optional dependency of its `vulkan` feature, which `strata-cli` forwards as its own. The default build has no GPU backend.

Engine boundary: the server talks to the `Engine` trait, so tests run against `MockEngine` and the real model runs through `CpuEngine`. With `--device vulkan` (or `auto` when Vulkan can run the model) the server runs `VulkanBackedEngine` for the Vulkan architectures, or the `nemochonk` matvec offload under `CpuEngine`; the choice is made at start (`device::choose`, ADR 0047/0061), for `nemochonk` at every load (S27-R011). There is no separate backend trait; the CPU kernels live inside `strata-engine` and `strata-gguf`.

## Loading a model file (as built, ADR 0059)
- **Tensors:** `GgufSet::view(name, dims, rule)` in `strata-gguf/src/view.rs` finds a tensor and checks its dims, blocks and length; the check itself (`check_shape`) is a pure function. Over it: `matrix`, `experts`, `grouped`, `f32_tensor` (`strata-engine/src/model.rs`) and the Vulkan readers (`strata-vulkan/src/weights.rs`, which scans small tensors for non-finite values).
- **Metadata:** `Keys` (`strata-engine/src/keys.rs`) reads keys under the architecture's prefix; each model's `<Hparams>::read` holds its own fallbacks and refusals, and `load` then only binds tensors. Rules shared by the MoE models are in `moe_lm.rs` and `model_support.rs`.
- **Tests:** `hparams_tests.rs` (metadata-only files), `tests/load_golden.rs` (every key and tensor of 23 synthetic files, missing or damaged; `STRATA_BLESS=1` records it again).

## Decisions kept apart from I/O (as built, `research/refactor-survey.md` section 13)
- **Vulkan memory and shape helpers:** `strata-vulkan/src/plan.rs` sizes cooperative tiles and decides memory policy; the device layer has one allocation path and counts only device-local allocations toward `device_bytes`. The other device-free rules live in `strata-vulkan/src/{plan,qwen4,qwen4_host_cache,offload}.rs` and `strata-engine/src/{expert_plan,indexer,ngram,le_bytes}.rs`; the retired HIP helper modules are recorded in `research/refactor-survey.md`.
- **Model arithmetic:** `model_support.rs` shares the DeepSeek V4 and V4.1 stream, partial RoPE and projection checks. `ngram.rs` calculates the extent of a table from the caller's offset/size pairs. `deltanet.rs` shares Q/K preparation and the per-head update; the decay differs between KDA and DeltaNet.
- **Device state:** `strata-vulkan` selects memory by policy and has one allocation path; only device-local allocations count toward `device_bytes`. Cooperative tile sizing lives in `plan.rs`. `strata-server/src/vulkan.rs` binds sequence slots and records operation outcomes in one place for the server.
- **A reply's text to its events:** `ReplyRoute` (`strata-server/src/reply_route.rs`): reasoning, rescued calls, the tool parser and the stop strings; text in, events out. `spawn_generation` owns the channel, the metrics and the cancelling.
- **`strata launch`:** `strata-cli/src/cmd/launch/plan.rs`: context, key, identity, the server's arguments and the reports. The identity strings are hashed into state files, so they must stay as they are.

## Qwen4 (`qwen4exp`) decode on Vulkan (as built, ADR 0061, `research/qwen4-vulkan-port.md`)
`strata-vulkan/src/qwen4.rs` (`Qwen4Vk`) runs the full graph on the device with a slot-indexed expert pool: rust-gpu
kernels for the hyper-connections, PLE, QSA indexer, gated attention/GDN, router and pooled experts, with GLSL for
the integer-dot matvec family and exact CPU-order Q4_K/Q5_K/Q6_K kernels (`kquant_matvec_ids_cpu.comp`) and
`q8k::swiglu_quant_k_cpu` for production decode. Cold routed experts live in the GGUF on SSD behind the pinned host
LRU (`qwen4_host_cache.rs`) and the expert slot pool has in-place `/v1/vram` resize, the VRAM governor
(`vram_governor.rs`), adaptive/profile passes (`device.expert_profile`, `device.expert_adapt_every`,
`device.expert_profile_save`) and MTP residuals. Production decode and the production full-cache device-id fallback
are placement-invariant and bit-identical across placements; the CPU pool is off by default on Vulkan because the
synchronous host matvecs are slower than device decode. Device top-K (S05-R014, `shaders/rust/src/topk.rs`,
`strata-vulkan/src/topk.rs`, `STRATA_DEVICE_TOPK`) hands the sampler the top candidates instead of the full logit row:
+2.9% decode (72.3 to 74.4 tok/s, three alternated rounds, Qwen4-35B-A3B Q5_K_XL at `vram_budget_mib=13824`, replies identical). Measured: 64K direct f32 prefill 411.7 tok/s; paired real-prompt
harness decode 63.2-90.4 tok/s, TTFT 4.74-4.92 s; a 5-token real-prompt parity run top-1 5/5 with relative error
2.3e-2 to 6.8e-2. Details and the open list are in `research/qwen4-vulkan-port.md`.

## Observability (as built, ADR 0020, S23)

- **Logging init:** `strata-server/src/logging.rs` (`build`/`init`, `LogConfig::from_config`, `LogGuard`), called by `strata serve` and `strata launch` in `strata-cli`. The only `tracing-subscriber` user; the `tracing` facade is in `strata-server`, `strata-vulkan` and `strata-cli`.
- **Spans and events:** `load{model}` (`strata::load`), `request{request_id,path,model}` (`strata::request`, entered on the generation worker in `strata-server/src/generation.rs`), `prefill`/`decode` (`strata::engine`) in `cpu.rs` and `device_seq.rs` (the Vulkan device engine); `strata::http` in the router guard; `strata::device` and `strata::cache` in the device and cache paths.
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
- `strata-engine`: model graph, KV/DeltaNet state, expert cache, sampling, MTP draft layer (`mtp`, the `Drafter` for speculative decoding); backend trait. Model graph, DeltaNet, sampling, MTP draft layer **built**; **expert placement planner built** (`expert_plan`; the device expert caches live in `strata-vulkan`); **backend trait not built** (no trait; CPU code is inline).
- `strata-backend-cpu`, `strata-backend-hip` (FFI to HIP runtime): kernels behind the backend trait. **Not built as separate crates.** The CPU path is inside `strata-engine`; the HIP backend existed as the optional crate `strata-hip` and was retired with wgpu by ADR 0061 (2026-12-31).
- `strata-gpu` (**optional wgpu/WGSL engine, retired** by ADR 0061 on 2026-12-31 with spec S19's wgpu-specific requirements): the historical wgpu/WGSL spike and device engine; no code remains in the tree. See ADR 0009-0018 and git history.
- `strata-server`: axum, OpenAI + Anthropic + Responses APIs, SSE, slots, Prometheus. **Built** for the subsets in S12a-S12h. *(the MCP client hub (S12g) was built, an opt-in chat feature; ADR 0006 is amended, not withdrawn.)*
- `strata-cli`: launch/status/stop/connect, later TUI (ratatui). **Partial**: launch/status/stop and connect exist; *(the `strata monitor` TUI exists, S14-R016..R018; ratatui is used.)*
- `strata-conformance`: harness replaying prompts against upstream and us, comparing logits/tokens. **Not built as a crate.** The equivalent is the llama.cpp oracle harness in `tools/oracle/` and the committed fixtures in `testdata/oracle/`; the upstream-service oracle (ADR 0005, second oracle) is not built.
- `strata-config`: not in the original target list; **built** (S13 config part).
- `strata-template`: not in the original target list; **built** (S03).

The server talks to an `Engine` trait; tests use a scripted mock (as upstream's `MockEngine`). The shipped server never spawns the upstream engine (ADR 0003). Upstream's engine protocol (line-based stdin/stdout: `--serve`, commands like VRAM/STOP/SAVE/RESTORE/QUIT) is a *reference for the trait's semantics*, not something we must reproduce.
