# Spec backlog

All `not-started` unless noted. "Sources" = where to study first. Order = suggested exploration order (dependencies first).
Status of this table is the source of truth for Gate 1.

| ID | Area | Primary sources | Status |
| --- | --- | --- | --- |
| S01 | GGUF container + quant block layouts (every type used by target packs, incl. custom Q2_0=42) | `include/strata/artifact/gguf_reader.hpp`, `third_party/llama.cpp/ggml/src/ggml-quants.*`, ggml.h | **implemented** ([S01](S01-gguf-and-quant-formats.md)); `strata-gguf` |
| S02 | Tokenizer: gpt2 BPE with `qwen35` pre-tokenizer, special tokens, detokenization (incl. partial-UTF8 streaming) | llama.cpp `llama-vocab.cpp`, `serve/test_detok.py`, pack `tokenizer/`, `tools/strata_tokenizer.py` | **implemented** ([S02](S02-tokenizer.md)) |
| S03 | Chat template (Jinja subset used), tool-call/reasoning formatting | `serve/chat_template.jinja`, `serve/chat_golden.json`, `serve/frontend.py`, pack `chat_template.jinja` | **implemented** ([S03](S03-chat-template.md)) |
| S04 | `qwen4exp` forward pass: embeddings, hyper-connections, full attention + indexer + mrope, DeltaNet/SSM layers, MoE router/experts/shared expert, PLE, norms, output head | `src/core/layer.cpp`, `graph.cpp`, `src/kernels/*`, `include/strata/kernels/{mrope,gr,native_ple_postops}.hpp`, paper PDF | **partly implemented** ([S04](S04-qwen4exp-forward.md)): shared machinery via `qwen35moe` (verified); qwen4exp-specific parts (HC, QSA, PLE) not yet |
| S05 | Sampling: temperature/top-k/top-p/min-p/penalties/seed, logprobs | `src/kernels/cuda/sampler.cu`, `include/strata/kernels/sampler.hpp`, `serve/server.py` | **implemented** ([S05](S05-sampling.md)) |
| S06 | Speculative decoding: MTP draft layer, prompt-lookup n-gram, verification/acceptance | `src/core/mtp.cpp`, `verify.cpp`, `src/spec` | **drafted (shallow)** ([S06](S06-speculative-decoding.md)) |
| S07 | KV cache + recurrent state: int8 KV, resident window, long-context behavior | `docs/KV_PREFETCH.md`, `src/core/session.cpp` | **drafted (shallow)** ([S07](S07-kv-and-state.md)) |
| S08 | Expert placement/cache/offload: VRAM cache, pinned RAM, CPU co-compute, profile file, elastic VRAM | `docs/{VRAM_ELASTIC,DISJOINT_EXPERT_CACHE,BATCHED_DMA}.md`, `src/core/expert_*.cpp` | **drafted (shallow)** ([S08](S08-expert-placement.md)) |
| S09 | Prefill pipeline (chunked, layer streaming, CPU share) | `src/prefill`, `docs/DETAILS.md` | **drafted (shallow)** ([S09](S09-prefill.md)) |
| S10 | Conversation/prompt cache, snapshots, message-boundary cache, save/restore | `src/core/conversation_*`, `docs/{MESSAGE_BOUNDARY_CACHE,PROMPT_CACHE_TAIL}.md` | **drafted (shallow)** ([S10](S10-conversation-cache.md)) |
| S11 | Backend abstraction + kernel catalogue + numerics policy; HIP kernel-language spike | `src/kernels`, `docs/AMD_HIP*.md` | **partly implemented** ([S11](S11-backend-and-numerics.md)): activation quantisers + quantised matmul contract verified; AVX2 for every integer-kernel type (Q4_K, Q5_K, Q6_K, IQ4_XS, IQ2_XXS, IQ3_XXS, IQ2_S, IQ3_S, IQ1_M, Q8_0, IQ4_NL, Q2_0) and the f32 dot, bit-identical to scalar (R010, ADR 0007); no AVX-512 or NEON |
| S12 | Server API: OpenAI chat/completions/models, Anthropic messages, Responses, SSE, tools, MCP client, structured output, reasoning handling, slots/parallel, cancel, errors | `serve/*.py` + tests | **partly implemented** ([S12](S12-server-api.md)): [S12a](S12a-openai-chat.md) OpenAI chat, [S12b](S12b-anthropic-messages.md) Anthropic Messages (+count_tokens), [S12c](S12c-responses.md) Responses (Codex subset), [S12d](S12d-tool-calls.md) tool calls: implemented and tested; [S12f](S12f-slots.md) slots save/restore implemented; [S12e](S12e-structured-output.md) structured output implemented (mock-tested); S12g (MCP hub) deliberately not written, see [ADR 0006](../decisions/0006-mcp-and-web-app-out-of-scope.md); [S12h](S12h-security.md) Host/Origin/CORS protection implemented |
| S13 | Config/run-config/presets, lazy load + idle unload, VRAM reserve | `serve/runconfig.py`, `strata-*.json` | **drafted** ([S13](S13-config-and-lifecycle.md)) |
| S14 | CLI: launch/plan/status/stop/show-key/connect/monitor, pack download, hardware detection | GitHub `strata_cli/`, `strata_control/`, `docs/TERMINAL_LAUNCH.md` | **drafted (scope+flags)** ([S14](S14-cli.md)); Python not read |
| S15 | Observability: Prometheus, telemetry, logs | `serve/{prometheus,telemetry}.py`, `docs/monitoring` | **drafted** ([S15](S15-observability.md)) |
| S16 | Pack format + model catalog + HF download | `setup.py`, packs dir, `docs/MODELS.md` | **drafted (shallow)** ([S16](S16-packs-and-catalog.md)) |
| S17 | Multi-architecture strategy for "any MoE" (arch registry, GGUF key mapping per arch) | llama.cpp `llama-arch.*`, `llama-model.cpp` | **drafted** ([S17](S17-multi-architecture.md)) |
| S17b | `qwen3moe` (M3): plain GQA with QK-norm + softmax-routed MoE, no shared expert, no delta-net | llama.cpp `src/models/qwen3moe.cpp`, `llama-graph.cpp` `build_moe_ffn`, `llama-model.cpp` | **drafted** ([S17b](S17b-qwen3moe.md)); engine implemented on synthetic fixtures; R010 llama.cpp oracle test committed |
| S17c | `qwen2moe` (M3): GQA with QKV biases and no QK-norm, unnormalised top-k routing, sigmoid-gated shared expert; `output.weight` required | llama.cpp `src/models/qwen2moe.cpp`, `llama-graph.cpp` `build_moe_ffn` (`norm_w = false`), `llama-model.cpp` | **drafted** ([S17c](S17c-qwen2moe.md)); engine implemented on synthetic fixtures; R011 llama.cpp oracle test committed |
| S18 | Vision input (images) | `docs/DETAILS.md#images`, `serve` | **deferred** (not requested; revisit) |

Cross-cutting open question: how much of upstream's behavior is specified only by the (unpublished-in-repo?) paper vs code.
