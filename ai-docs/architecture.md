# Architecture

The as-built structure. Two engines exist: the **CPU reference engine** and the **Vulkan** backend (ADR 0061).

## Crates

10 crates plus `xtask` (spec coverage, router-trace tools).

| Crate | Role |
| --- | --- |
| `strata-gguf` | GGUF reader and writer, split sets, quant block formats and dequantisers, integer dot kernels, AVX2 (`simd.rs`, the only SIMD module, ADR 0007) |
| `strata-reference` | pure, deterministic reference kernels (ops, quantisers, KV stores, RoPE, sampler, router top-k, QSA selection, test generators); the CPU engine re-exports them and the device tests use them as the oracle |
| `strata-tok` | byte-level BPE and SentencePiece tokenizers, pre-tokenizer registry, special tokens (S02) |
| `strata-template` | chat template rendering with minijinja (S03) |
| `strata-engine` | CPU engine for every supported architecture (`arch.rs`), shared MoE, attention and DeltaNet blocks, expert placement planner, speculation (prompt lookup, MTP drafter), prefix cache, slot files, sampler |
| `strata-config` | typed TOML config, validation, comment-preserving edit, env registry (S13) |
| `strata-server` | axum server: OpenAI Chat, Anthropic Messages, Responses, tool calls, MCP hub, structured output, slots, web app, metrics, logs, engine selection |
| `strata-vulkan` | the Vulkan backend: `ash` host layer, kernels, one engine per architecture, expert store and offload (`research/vulkan-engines.md`) |
| `strata-cli` | the `strata` binary (S14, S22) |
| `strata-testkit` | synthetic models and test helpers; dev-dependency only |

Dependencies: `gguf` depends on no workspace crate; `reference`, `tok` and `template` on `gguf`; `engine` on `reference`
and `gguf`; `vulkan` on `engine` and `gguf`; `server` on `config`, `engine`, `gguf`, `template`, `tok` and, with feature
`vulkan`, on `strata-vulkan`; `cli` on `server`, `config`, `engine`, `gguf`, `template` and `tok`, and forwards the
feature. The default build has no GPU backend.

Shaders: GLSL (`crates/strata-vulkan/shaders/*.comp`, compiled by `glslc`) is still most of the kernel set; the rust-gpu
kernels are in `shaders/rust` (ADR 0061). Files allowed to use `unsafe` are listed in `unsafe-allowlist.txt`.

## Engines and device selection

The server talks to the `Engine` trait (`strata-server/src/engine.rs`): `MockEngine` in tests, `CpuEngine` (`cpu.rs`,
families behind the `SeqLm` trait) and `VulkanBackedEngine` (`vulkan.rs`). Vulkan is the shared device engine across
vendors and platforms (ADR 0062). Each architecture implements `strata_vulkan::VkEngine` (`vk_engine.rs`), and the
server holds one as a `Box<dyn VkEngine>`. What only some engines do is a capability accessor (`ExpertTier`, `HostTier`,
`Rollback`, `DraftHead`, `ResidualStream`, `DeviceTopK`). Every engine reports `strata_engine::metrics::EngineMetrics`,
and `strata-vulkan/tests/engine_contract.rs` runs one contract over all of them.

`--device cpu|auto|vulkan` (`device.rs`, default `cpu`): `auto` tries Vulkan, then the CPU engine, and logs why it
skipped Vulkan (S19-R117). The Vulkan engines share one request path (`device_seq.rs`, `DeviceSeq`).

`nemochonk` is different: the CPU engine runs it and the card takes the dense `Q8_0` matvecs and an expert store
(`offload_device.rs`). The device is tried again at every load (S27-R011). `strata-vulkan/src/nemochonk.rs` holds its device
graph: every kind of block and the head, with the routed experts on the host or from an expert store on the graph's own device
(`nemochonk/graph.rs`, `graph/attn.rs`), and the whole model as one sequence (`nemochonk/seq.rs`, `NemoVk`, a `VkEngine`).
With `STRATA_NEMOCHONK_GRAPH=1` and an explicit `--device vulkan` the server serves the graph instead of the offload
(S27-R045); by default nothing uses it. Stages 1 to 4 pass their tests on the card; the whole model gave the CPU engine's bits on the real file (2027-01-02) at about half the offload's speed, so it stays opt-in. What needs no
device (byte plan, state conversion, sequence state) is `strata-engine/src/nemo_graph.rs`
([design](research/nemochonk-device-graph.md)).

VRAM policy (ADR 0056, 0063): the governor (`vram_governor.rs`) sizes the `qwen4exp` expert cache, the `nemochonk` expert
store and the other engines' expert pools around `device.vram_reserve_mib`. It grows and shrinks between requests; inside one it only shrinks, before a decode step or a
prompt piece (S19-R159). The `nemochonk` store is also dropped between passes inside a request.

Under it, the allocator (`vram_gate.rs`, ADR 0066) refuses any device-local allocation that would leave less than the floor
(768 MiB) free, and the pools make room instead of failing where they can (ADR 0067).

## Loading a model (ADR 0059)

- Tensors: `GgufSet::view(name, dims, rule)` (`strata-gguf/src/view.rs`) is the one checked reader. New loaders use it.
- Metadata: `Keys` (`strata-engine/src/keys.rs`) reads keys under the architecture prefix; each `<Hparams>::read` holds
  its fallbacks and refusals, and `load` only binds tensors.
- Tests: `strata-engine/tests/load_golden.rs` records what each synthetic file does with every key and tensor missing or
  damaged (`STRATA_BLESS=1` records again).

## Decisions kept apart from I/O

Extend these instead of adding inline conditions:

- `strata-vulkan/src/plan.rs`: cooperative tile sizes and memory policy.
- `strata-engine/src/{expert_plan,indexer,ngram,le_bytes,model_support,deltanet}.rs`: placement, indexer selection,
  n-gram table extent, byte reads, shared model arithmetic.
- `strata-engine/src/cpu_expert.rs`: which expert types host and card agree on, and the host feed-forwards of the experts
  missing at decode (S19-R196); `strata-vulkan/src/cpu_miss.rs` holds its buffers and the event guard.
- `strata-engine/src/kv_window.rs`: which cells a resident KV window's card ring holds (ADR 0068).
- `strata-vulkan/src/{offload,qwen4,qwen4_host_cache}.rs`: per-engine helpers.
- `strata-engine/src/{budget,meminfo}.rs`: what to give back or take to keep a memory reserve free (card or host), and
  the one `/proc/meminfo` parser (ADR 0063).
- `strata-vulkan/src/expert_pool.rs` (bookkeeping, no device code), `pooled.rs` and `mx_pool.rs` (`gpt-oss` MXFP4): the
  resizable routed-expert pools (ADR 0063); `weights.rs`: device-free weight preparation of the `qwen4exp` and `qwen35`
  engines; `topk.rs`: host side of the device top-K.
- `strata-vulkan/src/{vram_gate,slab_plan,make_room}.rs`: whether an allocation is admitted, how pooled experts fill
  slabs, and the bounded free-and-retry (ADR 0066, 0067).
- `strata-vulkan/src/seq.rs`: the token checks, matrix loading, attention-KV state and dense output head that several
  engines share, with the weight roles and their types (`Role`). An engine keeps only what differs (its recurrent
  state; `qwen35`'s wider types).
- `strata-vulkan/src/routed_gqa.rs`: the engine of `qwen3`/`qwen3moe`, `qwen2moe` and Mixtral; their files keep the
  loaders and the differences (ADR 0065 item 8). With `device.kv_resident` each layer's card KV is a ring, the full
  cache is in host memory and older cells are staged per layer (ADR 0068).
- `strata-vulkan/src/qwen35.rs` (`matvec_rows`, `matvec_rows_shared`): the matrix products of the shared layer path.
  `plan::kquant_grid` picks the k-quant kernel: `kquant_matvec_tiled` for 4 rows and more, `kquant_matvec_t` below
  (S19-R194).
- `strata-vulkan/src/hybrid.rs` (`RoutedRow`): the matrix product, residual add, head, routed-layer submissions and
  expert gather/scatter over `t` rows of `granite`, `nemotron`, `lfm2`, `gemma4` and `bailingmoe3` (one token is
  `t = 1`; a prompt piece is up to 64, S19-R193, which `bailingmoe3` does not take); `mla.rs`: the latent-attention
  kernels (cache write, query split, score, softmax, value sum) of `deepseek2` and `bailingmoe3`; `mamba_row.rs`: the
  `Mamba2` mixer and attention of `granite` and `nemotron`; `row_state.rs`: sequence state of `granite`, `nemotron` and
  `lfm2`.
- `strata-server/src/reply_route.rs` (`ReplyRoute`): reply text in, events out (reasoning, rescued calls, tool parser,
  stop strings).
- `strata-cli/src/cmd/launch/plan.rs`: context, key, identity, server arguments and reports. The identity strings are
  hashed into state files, so they must not change.

## `qwen4exp` on Vulkan

`Qwen4Vk` (`strata-vulkan/src/qwen4.rs`) runs the whole graph on the card with a slot-indexed expert pool. Cold routed
experts stay in the GGUF on SSD behind a pinned host LRU (`qwen4_host_cache.rs`). Production decode and the full-cache
device-id fallback give bit-identical results for every expert placement; the CPU expert pool is off by default. Device
top-K (S05-R014, `STRATA_DEVICE_TOPK`) hands the sampler the best candidates instead of the full logit row. Speed and
evidence: `research/vulkan-engines.md`.

## Observability (ADR 0020, S23)

- `strata-server/src/logging.rs` installs the only `tracing-subscriber` outside tests; `strata-engine` and `strata-gguf`
  emit `tracing` events (device notices, route trace, bad env values), and the engine takes some timings of its own
  (`prof.rs`, `speculate.rs` and others).
- Step stats travel in `GenStats.steps` (`engine.rs`); the CPU engine is timed only as a whole call.
- `metrics.rs` renders `/metrics` by hand; `request_log.rs` writes per-request records off the request path.

## Upstream

The reference project (read-only checkout at `/var/lib/strata/strata`) is a C++/CUDA/HIP engine behind a Python server.
We do not spawn it or depend on it (ADR 0003); see `research/upstream-survey.md`.
