# Specs

The one place for per-spec status; the specs themselves hold requirements and limits. Engines are CPU (the reference) and
Vulkan (`--device vulkan`). "Real" means compared on a real model file, "synthetic" on generated files or fakes only.
Requirement ids are written in bold where defined; `cargo run -p xtask -- spec-coverage` counts them against the tests.
Design order: the spec (and its ADR) before the tests and the code.

| Spec | Area | Status |
| --- | --- | --- |
| [S01](S01-gguf-and-quant-formats.md) | GGUF container and quant layouts | Built (`strata-gguf`); upstream's repacked pack format is out of scope |
| [S02](S02-tokenizer.md) | Tokenizers | Built (BPE, SentencePiece, Gemma 4); no real `llama-bpe` file checked |
| [S03](S03-chat-template.md) | Chat templates | Built (`strata-template`, minijinja) |
| [S04](S04-qwen4exp-forward.md) | `qwen4exp` forward pass | CPU and Vulkan, CPU checked on real files; single text sequence only (no 2-D positions) |
| [S05](S05-sampling.md) | Sampling | Built |
| [S06](S06-speculative-decoding.md) | Speculative decoding | Prompt lookup and MTP built; `--mtp` for `qwen4exp` only (Vulkan Bonsai uses its file's own head) |
| [S07](S07-kv-and-state.md) | KV cache and state | KV formats, rollback, slots built; resident KV window (R005) on four Vulkan engines |
| [S08](S08-expert-placement.md) | Expert placement and cache | Vulkan expert cache and profile for `qwen4exp`; pools and governor also for the other MoE engines (ADR 0063), with the in-request guard (S19-R159) |
| [S09](S09-prefill.md) | Prefill | Chunked prefill built |
| [S10](S10-conversation-cache.md) | Conversation and prompt cache | In-memory cache built; no disk form (slot files are S12f) |
| [S11](S11-backend-and-numerics.md) | Numerics and CPU kernels | AVX2 kernels and the scalar reference; no AVX-512 or NEON |
| [S12](S12-server-api.md) | Server API, endpoint inventory | Built except the paths it marks not built |
| [S12a](S12a-openai-chat.md) | OpenAI chat | Built; no images, `n` or `logprobs` |
| [S12b](S12b-anthropic-messages.md) | Anthropic Messages | Built; no images or server tools |
| [S12c](S12c-responses.md) | Responses API | Built, stateless, Codex subset |
| [S12d](S12d-tool-calls.md) | Tool calls | Built |
| [S12e](S12e-structured-output.md) | Structured output | Built; tests use a mock engine |
| [S12f](S12f-slots.md) | Slot save and restore | CPU and Vulkan; no `erase` |
| [S12g](S12g-mcp-client.md) | MCP client hub | Built, opt-in, chat completions only |
| [S12h](S12h-security.md) | Host, Origin, auth | Built; one rule in R007 not met |
| [S13](S13-config-and-lifecycle.md) | Config and lifecycle | Built |
| [S14](S14-cli.md) | CLI | `plan`, `status`, `stop` and `show-key` are `launch` flags, not commands |
| [S15](S15-observability.md) | Metrics, status, request records, monitor | Built; the request-record drop count is not exported to `/metrics` |
| [S16](S16-packs-and-catalog.md) | Downloads, catalog, data assets | Built |
| [S17](S17-multi-architecture.md) | Architecture registry | CPU and Vulkan; `LayerPlan` does not drive the forward pass; no extra-tensor warning |
| [S17b](S17b-qwen3moe.md) | `qwen3moe` | CPU real, Vulkan synthetic; Vulkan has f32 KV only |
| [S17c](S17c-qwen2moe.md) | `qwen2moe` | CPU real, Vulkan real (approximate); no Q2_K/Q3_K on Vulkan |
| [S17d](S17d-mixtral.md) | Mixtral | CPU real, Vulkan synthetic plus one short real-file reply (Q2_K) |
| [S17e](S17e-gptoss.md) | `gpt-oss` | CPU and Vulkan, real; f32 KV on Vulkan |
| [S17f](S17f-deepseek2.md) | `deepseek2` | CPU and Vulkan, real V2-Lite (weak bound); full V2/V3 not run |
| [S17g](S17g-deepseek32.md) | `deepseek32` | CPU real 4-layer file, Vulkan synthetic; full model not run |
| [S17h](S17h-deepseek4.md) | `deepseek4` | CPU (real, weak bound) plus Vulkan F32 matvec offload (synthetic); speed unmeasured |
| [S17i](S17i-deepseek41.md) | `deepseek41` | CPU (real, loose bound) plus Vulkan F32 matvec offload (synthetic) |
| S18 | Vision input | Not built, no spec (ADR 0023) |
| [S19](S19-gpu-backend.md) | Vulkan device backend | Built; not met: no layer split, no device-loss replay, no rollback by position, parts of the governor |
| [S20](S20-rope-scaling.md) | Rope scaling | CPU only, synthetic; some Vulkan families refuse a scaled file, `qwen4exp` and `qwen35`/`qwen35moe` ignore its keys |
| [S21](S21-web-app.md) | Web app | Built; synthetic tests, not checked in a real browser; shared settings not persisted |
| [S22](S22-mcp-server.md) | `strata mcp` server | Built; fakes plus one real-file hand run; no real assistant client connected |
| [S23](S23-logging.md) | Logging and metrics records | Built; no Vulkan phase split or load span |
| [S24](S24-hip-new-architectures.md) | Vulkan paths for `gpt-oss`, `deepseek2`/`32`, hybrid models | CPU and Vulkan; synthetic in the spec; no layer split, no general `Q4_0` kind |
| [S26](S26-nemochonk.md) | `nemochonk`, CPU engine | Real file checked against llama.cpp; long prompts slow on the CPU; no MTP or vision |
| [S27](S27-nemochonk-hip.md) | `nemochonk` offload and expert store | Vulkan offload and store, part real-file; whole-model device graph opt-in and slower than the offload; store takes `MXFP4` only |

S25 (DSpark) was removed with its code (ADR 0027). Kernel and per-model evidence: [vulkan-engines](../research/vulkan-engines.md).
