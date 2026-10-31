# ai-docs index

Status: **a working CPU reference engine, server and CLI exist** (see [Current state](#current-state)). Marks used below:
**implemented** = in code and tested; **partial** = some requirements done, the rest open; **drafted** = spec written, little or no code;
**deferred** / **not implemented** = not built, on purpose or not yet. Anything not marked as verified is not verified.

## Foundation

- [vision.md](vision.md): what "pure-Rust Strata" means, goals, non-goals
- [architecture.md](architecture.md): the current crate map, plus the upstream map (surveyed) and the target (aspirational parts marked)
- [roadmap.md](roadmap.md): phased plan; the status header at the top records what has happened since it was written
- [glossary.md](glossary.md): terms, defined once
- [process.md](process.md): spec -> tests -> code gates, requirement IDs, status values
- [stage-a-status.md](stage-a-status.md): the spec-depth ledger (historical snapshot)
- [stage-b-plan.md](stage-b-plan.md): the Stage B plan (historical; the workspace it describes now exists)
- [unsafe-allowlist.txt](unsafe-allowlist.txt): the only files that may contain `#[allow(unsafe_code)]` (S11-R011)

## Specs (`specs/`)

Status column is the spec's own status line. Coverage is what `cargo run -q -p xtask -- spec-coverage` reports at the time of writing (see [Current state](#current-state)).

| Spec | Topic | Status |
| --- | --- | --- |
| [S01](specs/S01-gguf-and-quant-formats.md) | GGUF container, quant block formats | drafted; geometry and 12 quant types verified bit-exact vs ggml |
| [S02](specs/S02-tokenizer.md) | Tokenizer: gpt2 BPE, pre-tokenizers `qwen35`/`qwen2`/`llama-bpe`, SentencePiece (`llama`) | implemented and tested (SPM tested on synthetic and llama.cpp vocab, no real Mixtral file) |
| [S03](specs/S03-chat-template.md) | Chat template (minijinja) | implemented and tested |
| [S04](specs/S04-qwen4exp-forward.md) | `qwen4exp` forward pass (HC, QSA, PLE, MTP-adjacent parts) | partial: qwen4exp runs on the real pack; QSA verified vs llama.cpp; spec not reviewed |
| [S05](specs/S05-sampling.md) | Sampling (incl. Gumbel mode, R010) | implemented and tested |
| [S06](specs/S06-speculative-decoding.md) | Speculative decoding: prompt lookup, MTP draft layer, verify window | partial: prompt lookup and MTP implemented (MTP off by default and slower on the real pack); opt-in sampled modes: R021 for prompt-lookup drafts, set by config `speculation.accept = "probabilistic"` (S13-R011; `serve --config` / `launch --config` only; synthetic evidence only); R020 is met for lookup drafts by R002; R021 with a draft distribution and MTP coupled drafting not implemented |
| [S07](specs/S07-kv-and-state.md) | KV cache and recurrent state | drafted, partial (KV formats f32/f16/int8/q4_0/k8v4); resident window R005 not implemented |
| [S08](specs/S08-expert-placement.md) | Expert placement, cache, offload | partial: profile file and placement planner implemented and tested, not wired into an engine; adaptive tier R013 and VRAM elastic R016 not implemented |
| [S09](specs/S09-prefill.md) | Prefill (chunked, batched) | implemented (batched prefill bit-identical to token-by-token) |
| [S10](specs/S10-conversation-cache.md) | Conversation / prompt cache, slot save-restore | partial: LRU prefix cache implemented and tested; slot files implemented for all five CPU architectures (round trips on synthetic models and on real `qwen3moe` and `qwen4exp` files) and for the attention-only device engines (S19-R103) |
| [S11](specs/S11-backend-and-numerics.md) | Backend abstraction, numerics contract, kernels | partial: scalar reference kernels; AVX2 integer and f32 dot kernels (ADR 0007); no AVX-512/NEON; wgpu spike and the S19 G1 and G2 device layers (R013, test-only); HIP not started |
| [S12](specs/S12-server-api.md) | HTTP server master spec | partial (see S12a-S12h) |
| [S12a](specs/S12a-openai-chat.md) | OpenAI Chat Completions | implemented for the text subset |
| [S12b](specs/S12b-anthropic-messages.md) | Anthropic Messages (+ count_tokens) | implemented for text, thinking, tool use (forced `tool_choice` via S12d-R007); images not done |
| [S12c](specs/S12c-responses.md) | OpenAI Responses (Codex subset) | implemented, stateless |
| [S12d](specs/S12d-tool-calls.md) | Tool calls (parser, OpenAI wire shape) | implemented for the basic path; forced `tool_choice`; streamed arguments on OpenAI Chat (R012), Anthropic Messages and Responses (R013); value and block ends of upstream #210 (R015: a value may hold `</parameter>`, `</tool_call>`; MockEngine tests only); reasoning rescue of calls written inside `<think>`, with the recovery forms too (R014, R016; upstream rescues only the template form); custom-tool input not streamed; real-model streams measured (OpenAI Chat, Anthropic, Responses) |
| [S12e](specs/S12e-structured-output.md) | Structured output (`response_format`) | implemented; mock-tested plus one real-model smoke run |
| [S12f](specs/S12f-slots.md) | Slot save/restore | implemented for all five CPU architectures (real-file round trips on `qwen3moe` and `qwen4exp`) and, on the device, for the attention-only engines (S19-R103) |
| [S12g](specs/S12g-mcp-client.md) | MCP client hub (stdio and Streamable HTTP) | implemented and tested: config/import, hub, both transports, results (R002–R013) and the opt-in chat tool loop with `strata_mcp` events, `GET /mcp`, own-page/structured/forced rules (R001, R014–R021); upstream tests 1–25 ported; no real MCP server run |
| [S12h](specs/S12h-security.md) | Host/Origin/CORS protection | implemented |
| [S12-test-ledger](specs/S12-test-ledger.md) | Upstream test names grouped by area (input to S12) | reference |
| [S13](specs/S13-config-and-lifecycle.md) | Config file, run-config, model lifecycle | partial: config crate implemented; lazy load and idle unload implemented; VRAM reserve implemented for the device engine (`device.vram_reserve_mib`, default 700); no HIP backend |
| [S14](specs/S14-cli.md) | CLI `strata` | partial: serve, launch, doctor, models list/catalog/pull, connect (print/write/check) for opencode, claude-code, codex, chat; omp/pi/Hermes/OpenClaw print only (R014; write/check refused, R015: settings format not in upstream); config import/env implemented |
| [S15](specs/S15-observability.md) | Metrics, logs, telemetry | partial: `/metrics` (JSON and Prometheus, with the tool-call, reasoning-rescue and cache counters of R023/R024), request logs (`STRATA_LOG`), hardware telemetry (JSON and Prometheus gauges, omitted when unavailable), monitor request records (`/api/requests`, bodies captured when `server.api_monitor` is on); live gauges except `last_hit_rate` (open, listed in the spec) |
| [S16](specs/S16-packs-and-catalog.md) | Model files, packs, catalog, downloads | partial: split sets, digests, completeness check, resumable verified downloads |
| [S17](specs/S17-multi-architecture.md) | Multi-architecture strategy ("any MoE") | partial: shared blocks pass 1-2 done; attention and linear arms still open (R002) |
| [S17b](specs/S17b-qwen3moe.md) | `qwen3moe` | implemented; llama.cpp oracle on a synthetic file; no real file |
| [S17c](specs/S17c-qwen2moe.md) | `qwen2moe` | implemented; llama.cpp oracle on a synthetic file; open S17c-U12 (Q8_0 float-order deviation); no real file |
| [S17d](specs/S17d-mixtral.md) | Mixtral (`llama` with experts) | implemented; llama.cpp oracle on a synthetic file; Q8_0 drift finding closed (ADR 0008); no real file |
| S18 | Vision input | deferred (not requested; no spec file) |
| [S19](specs/S19-gpu-backend.md) | GPU backend: device graph, op list, numerics, memory budget, MoE, integer kernels, typed errors, multi-layer graph, model loader and GpuEngine (G3b), G1-G5 | drafted; G1 (dense layer), G2 (MoE layer, R013-R020), G2b (integer kernels for all twelve weight types, R021-R034), G2c (typed errors, device-loss state, shared arena, R035-R040) and G3a (N-layer graph with head and argmax, R041-R046) implemented as test-only harnesses; G3b (loader, GpuEngine, S19-R047..R058) implemented as a test-only harness on synthetic files; G3d (K-quant embedding gathers and tied K-quant heads, S19-R075..R078) built as a test-only harness; G3e (IQ and Q2_0 embedding gathers, tied head included, S19-R100) built as a test-only harness on synthetic files; S19-R101 prefix reuse by rollback (attention-only engines) and S19-R102 mixed shared-expert kinds built as test-only harnesses; G4 partial (S19-R059); G5 partial (`--device cpu|gpu|auto`, S19-R068..R074, ADR 0015: the device engine behind the server for plain generation, feature `gpu`, synthetic files only; real-file parity (S19-R079) fails the cap; speed measured on the real file (S19-R080)); G3c (residency with a CPU fallback by layer split, S19-R060..R067, ADR 0014): step 1 (CPU partial forward), step 2 (device prefix stack, `HybridEngine` with `Split`, synthetic-file parity for qwen3moe, qwen2moe and mixtral at K=0, K=1, K=N-1 and K=N) and step 3 (device-loss replay on the CPU, R065; free-VRAM read from sysfs and the `Auto` OOM retry, R063) built as test-only harnesses; timing measured on a real file (R066 e, S19-R080); real-file parity FAILS the cap (S19-R079) | R083 real-file acceptance (test-only, K=35 at 12800 MiB): (a) holds after its revision (30 steps over 2e-6, all explained by CPU-side quant flips, injected replay within 2e-7), (b) holds, (c) FAILS (2.076e-1 against the noise floor 1.616e-1); test left failing;
| [S20](specs/S20-rope-scaling.md) | Rope scaling (`none`/`linear`/`yarn`) for context extension: the ggml math, model-file keys, config, CLI flags, the `none` bit-identity gate, the device refusal | **implemented and tested on synthetic models**; the `none` regression gate is bitwise, `linear`/`yarn` match independent f64 references; no real file with `rope.scaling.*` keys has been run |
| [S21](specs/S21-web-app.md) | Built-in web app: the upstream chat/monitor pages embedded unchanged, the static routes (`/`, `/web/*`, `/fonts/*`, `/api-monitor`) and `/settings` (shared sampling defaults) | **implemented and tested**; assets are third-party (ADR 0017); the monitor's request capture (S15-R007) is built; image input, the speed-projection control and shared-settings persistence are not covered (listed in the spec) |
| [S22](specs/S22-mcp-server.md) | `strata mcp`: Strata as an MCP server (stdio, JSON-RPC 2.0) for the user's AI assistant: status, models, catalog pull, start/stop, logs, a speed test and connect info, mapped onto the CLI's `launch`, `doctor`, `models`, `connect` and the server's HTTP surface | **implemented and tested**; upstream's installer, setup tables and separate engine/setup logs are not offered (reasons in the spec); tests use synthetic files and fake servers, not a real model start |

Helper: [specs/README.md](specs/README.md) is the spec backlog table (S01-S22) with the same statuses.

## Decisions (`decisions/`)

- [0001](decisions/0001-scope-and-order.md) docs-first; conformance oracle before code; engine last (accepted)
- [0002](decisions/0002-purity-definition.md) "pure Rust" means no non-Rust code of our own; vendor GPU FFI allowed (accepted; WGSL shaders in `strata-gpu` are an open question for the maintainer)
- [0003](decisions/0003-scope-update.md) scope update: no desktop app, no upstream runtime dependency, any MoE, CLI in scope (accepted)
- [0004](decisions/0004-milestones-and-cli-scope.md) milestone order, first real model (`qwen35moe` before `qwen4exp`), CLI scope (accepted)
- [0005](decisions/0005-test-oracles-and-fixtures.md) test oracles, fixtures, provenance (accepted)
- [0006](decisions/0006-mcp-and-web-app-out-of-scope.md) MCP client hub and web-app chat features out of scope (accepted; **amended**: S12g built as an opt-in chat-completions feature; **amended**: the web page built, see ADR 0017)
- [0007](decisions/0007-scoped-unsafe-simd.md) AVX2 integer kernels behind one scoped `unsafe` module (accepted, amended)
- [0008](decisions/0008-mixtral-is-llama-with-experts.md) Mixtral is `llama` with experts; dense llama is refused (accepted)
- [0009](decisions/0009-gpu-wgpu-wgsl-spike.md) GPU spike: wgpu/WGSL, optional `strata-gpu` crate; spike result plus G1 follow-up notes, **not** accepted as a backend
- [0010](decisions/0010-moe-routing-on-device.md) MoE routing on the device: CPU tie order in the device top-k, a 1e-5 probability margin at layer level, counted routing flips (G2 harness)
- [0011](decisions/0011-k-quant-kernels-on-device.md) Integer matvec kernels on the device: `WeightKind` with CPU activation types, device Q8_K and Q8_0 quantisers, `dot4I8Packed` with a sign split, lookup tables as storage buffers; the flip-sweep finding (G2b harness)
- [0013](decisions/0013-model-loader-and-gpu-engine.md) Model loader and GpuEngine on the device: no new crate, the engine's loaders validate, F16/BF16 router rounding, device embedding gather, budget before upload (G3b harness)
- [0012](decisions/0012-multi-layer-graph-and-typed-errors.md) Multi-layer device graph: error scopes and a device-loss state, a shared arena, one readback per token with the device argmax, teacher-forced comparison (G2c and G3a harness)
- [0014](decisions/0014-residency-layer-split-with-cpu-fallback.md) Residency with a CPU fallback by layer split (K device layers, the rest and the head on the CPU), not expert streaming; accepted, G3c built as a test-only harness (steps 1 to 3: split, loss replay, free-VRAM retry; no timing)
- [0017](decisions/0017-embedded-web-app-assets.md) Embedded web app assets: unmodified upstream HTML/CSS/JS/SVG/fonts compiled into the binary (accepted; ADR 0002 is not broken by third-party assets; alternatives: own Rust/WASM page, serve from disk)

## Research (`research/`)

- [qwen4exp-findings.md](research/qwen4exp-findings.md): first-target model architecture facts
- [upstream-survey.md](research/upstream-survey.md): what upstream contains, sizes, risks (measured by `wc`, not by reading every file)

## Tools and oracles

Outside `ai-docs/` but part of the evidence chain:

- [../tools/oracle/README.md](../tools/oracle/README.md): the llama.cpp oracle harness (CPU-only libllama build, fixture generators, trace tools)
- [../tools/analysis/](../tools/analysis/): GGUF inspection helpers (`gguf_dump.py`, `gguf_get.py`, `census.py`, `verify_geom.py`)
- [../tools/](../tools/): table and corpus generators (`gen_tables.py`, `gen_unicode_tables.py`)
- [../scripts/ci.sh](../scripts/ci.sh): the single CI entry point (fmt, clippy `-D warnings`, tests, spec coverage)

## Testdata (`../testdata/`)

- `oracle/`: llama.cpp reference logits for synthetic models (`*_synth_f32.txt`, `*_synth_q8_f32.txt`, plus the `sections1111` reproductions) and the Mixtral routing file. Provenance headers are in the files.
- `quant/`: one fixture per quant type (`q2_0`, `q4_K` ... `iq4_xs`), generated by `tools/oracle/gen_quant_fixtures.c`; `PROVENANCE.md`.
- `tokenizer/`: pre-tokenizer and SPM goldens (`pre_golden.json`, `pretok*.json`, `spm_synth*.gguf/json`, `spm_real.json`), `corpus.json`.
- `template/`: chat template corpus and two real templates (`qwen36.jinja`, `swift.jinja`).
- `sampler/`: Philox and sampler cases; `PROVENANCE.md`.
- `actquant/`: activation quantiser fixtures.

## Current state

**Implemented and verified**

- **Reference CPU engine, real files:** `qwen35moe` (Qwen3.6-35B-A3B) matches llama.cpp on the real file (next-token KL 4.6e-3, same top-5, ledger); `qwen4exp` (Swift 1.5 IQ2_XS pack) runs end to end with QSA verified against llama.cpp on the pack. Speed is low: about 0.9 decode tok/s on the Swift pack, because the 68 GB pack does not fit in 62 GB RAM and first-touch paging dominates.
- **Reference CPU engine, synthetic files only:** `qwen3moe`, `qwen2moe`, `mixtral` match llama.cpp on small synthetic GGUFs (worst logit deviation 1.5e-6, 4.5e-6, 2.1e-6 in f32; Mixtral Q8_0 agrees to 4.8e-7 with 27/27 routing decisions equal). No real file for these three has been loaded.
- **Server** (`strata-server`, axum): OpenAI Chat, Anthropic Messages (+count_tokens), OpenAI Responses (Codex subset); tool calls; structured output; slot save/restore; `/metrics`; Host/Origin/CORS guard; the built-in web app (chat page, monitor, `/settings`; S21). Verified over a scripted mock engine and by manual runs against the Qwen3.6 model.
- **CLI** (`strata-cli`): `serve`, `launch` (`--plan`, `--status`, `--stop`), `doctor`, `models list|catalog|pull`, `connect` (print, `--write`, `--check`; print only for omp/pi/Hermes/OpenClaw), `config import/env`, `mcp` (Strata as an MCP stdio server for the user's assistant, spec S22).
- **Kernels:** AVX2 integer dot kernels for every integer-kernel type plus the f32 dot, bit-identical to the scalar path (ADR 0007); all 15 S01 types dequantise and multiply within tolerance of an f64 reference.
- **Tokenizer:** gpt2 BPE with the `qwen35`, `qwen2` and `llama-bpe` pre-tokenizers; SentencePiece (`llama`). Goldens against llama.cpp: real Qwen vocabulary 1704/1704; SPM on a synthetic vocabulary and on llama.cpp's own SPM test vocabulary.
- **Spike and G1 (not a backend):** `strata-gpu` (optional, wgpu 30 / WGSL, ADR 0009, S19): spike kernels (Q8_0 and IQ2_S matvec, gated delta-net step; worst relative error 1.6e-7 and 6.6e-7 against the CPU path) and the G1 device graph: one dense qwen3moe-style layer in one submission per token, per stage 4.4e-7 against the CPU ops, end to end 1.6e-7 to 2.3e-7 on three shapes and 4.8e-3 on one token of a fourth, where one attention-output quant differs and cascades (S19-R010; flip-aware bound 2e-2). Release timing for one 50 MB layer: 438 us wall per token on the device, 246 us GPU pass, 1141 us on the CPU reference. Benchmarks are ignored tests. No model uses the crate. Tests skip without a Vulkan adapter.
- **G2 (not a backend):** the MoE layer (`strata_gpu::MoeLayer`, S19-R013..R020) runs router, softmax, top-k, indirect expert matvecs, SwiGLU, combine and an optional shared expert in the attention layer's submission. 0 routing flips and 3 exact-tie tokens on four shapes; stages at most 6.5e-7; end to end at most 1.4e-3 (flip-aware). Tie order and the margin rule: ADR 0010. Timing for three rotated 128-expert layers (2048 hidden, expert width 512, top-8): 635 us wall and 356 us GPU pass per token (the GPU figure with warm weights) against 3213 us for the CPU layer; process VRAM peaked at 1402 MB, inside the budget, after two memory fixes in `strata-gpu` (S19-R020). Not done: the model-file loader, whole-model KV, prefill, sampling on device, multi-layer graphs (the bench runs three layers in turn, not one graph), and expert types other than Q8_0.
- **G3b (not a backend):** `strata_gpu::GpuEngine` and `load_on` load a qwen3moe, qwen2moe or mixtral GGUF file onto the device with the token embedding gathered on the device, one submission per greedy token, a budget refused before upload, and a reset. Teacher-forced parity with the CPU engine over 24 tokens for eleven configurations (synthetic and the engine's own fixtures; F32, Q8_0, IQ2_S, Q4_K; F16 and BF16 norms and routers; tied head): 24 of 24 greedy tokens agree in each; five tokens exceed 2e-2 (worst 3.7e-2; all five explained, S19-R059: three origins, each a quantiser rounding flip after float-order noise, then a cascade; routes identical; no kernel fault; the bound was relaxed after the first failing runs). Speed on a 429 MB synthetic qwen3moe: device 1116 us per token against the CPU engine's 3646 us. Not done: real files, qwen35moe and qwen4exp layers, prefill, sampling beyond greedy, residency and RAM fallback (G3c; the layer split is built as a test-only harness, the loss replay is not), server and CLI integration. Decision: ADR 0013.
- **G3d (not a backend, S19-R075..R078):** the token embedding may also be a Q4_K, Q5_K or Q6_K table, gathered on the device bit for bit against `Matrix::row_into` (the op test at width 512; Q5_K has no model-level test). A tied K-quant table is the head (Q4_K, Q5_K or Q6_K matvec). Synthetic qwen3moe parity over 24 teacher-forced tokens: Q4_K embedding with F32 layers (F32 bounds, worst 1.9e-6); tied Q6_K head (worst 1.1e-6) and tied Q4_K head (worst 3.1e-7) under the quantised bounds; all 24 of 24 agree in each. The IQ embedding tables were still refused then (**amended**: built, G3e below). Not done: real files.
- **G3e (not a backend, S19-R100):** the token embedding may also be a Q2_0, IQ4_NL, IQ4_XS, IQ2_S, IQ2_XXS, IQ3_XXS, IQ3_S or IQ1_M table (every remaining type with a CPU row dequantiser), gathered bit for bit against `dequantize_row` (op test width 768, vocabulary 64, five rows; one item shader per kind, `gq_*.wgsl`, reading the `kquant.rs` lookup tables); a tied table of any of them is the head through the kind's own matvec. Mutation (IQ4_NL codebook index masked) caught (192 of 768 values differ). Model parity (synthetic qwen3moe, 24 teacher-forced tokens, F32 projections): untied 24 of 24 agree per kind, worst logit relative error 1.5e-6 to 4.6e-6 (F32 bounds); tied 24 of 24 agree, worst 1.3e-7 to 3.7e-6 (quantised bounds); no flip, no soft token. Not done: real files, timing.
- **G4 real file and G5 speed (S19-R079..R082; test-only):** qwen3moe Q4_K_M (30B-A3B, 48 layers) on the device, K=36 under the 13312 MiB budget. Parity over 7 teacher-forced prompts (250 feeds): 240 agree, 10 disagree, all 10 inside the flip bound, **but the worst logit relative error is 1.221e-1, over the 5e-2 cap at 48 feeds, 239 feeds above 2e-2; the test FAILS. Cause found (not a device fault): the file is numerically sensitive: a 1e-7 perturbation of the CPU alone moves its logits by 0.18, through discrete Q8_K activation flips and top-8 route changes once inputs diverge; device stages agree at float-noise level (S19-R079 "Cause of the S19-R079 failure"). The bound is unchanged; the criterion is an open decision.** Decode (release, RX 9070 XT): pure CPU 92.6 ms/token (10.8 tok/s); hybrid K=12 75.6, K=24 59.4, K=36 42.7 ms/token (23.4 tok/s); the greedy tokens equal the CPU's in every row. Peak card use 13079 MiB over the baseline. Not a server throughput claim. **S19-R083 (final run, budget 12800 MiB, K=35):** (a) holds (30 layer steps over 2e-6, all explained by CPU-side Q8_K flips at att, h2 or act, worst 8.6e-4 against 1e-3; the injected replay is within 2e-7 on every step); (b) holds (239 of 250 agree); (c) FAILS (device worst 2.076e-1 against the CPU noise floor 1.616e-1); the test is left failing at (c).
- **G6/G7 qwen4exp and qwen35moe on the device (S19-R084..R099, ADR 0016; the user approved the subsystem: "Go ahead and build whatever's missing"):** CPU split of both forwards (R087), device BF16/F16 matvec (R089), gated delta-net mixer (R090), gated attention and hyper-connections (R091), MoE block without attention and with per-matrix shared kinds (R092), full layers from a GGUF (R093 qwen4exp, R098 qwen35moe), PLE block on the device (R097; the Swift pack has it on layer 1), `Hybrid4Engine`/`Hybrid35Engine` (R094, R099) and `--device gpu|auto` for both (R095, R099). All parity numbers are on synthetic files (blocks 1e-7..1e-5, chained streams up to 3.6e-3, judged against the CPU engine's own sensitivity to a 1e-6 nudge). **Real Swift pack (qwen4exp IQ2_XS, 68 GB, S19-R096):** K = 16 of 48 under 12800 MiB (peak delta 12554 MiB), decode 2.17 tok/s against 1.83 tok/s for the CPU engine (1.19x; the CPU baseline is slow because the file exceeds the 62 GB of RAM); parity is **not decidable** at logit level (the pack turns a 1e-6 perturbation into 3.6e-1 on the CPU alone): 17 of 48 argmax disagreements, all inside the flip bound, worst 3.67e-1 against a CPU floor of 3.62e-1; no per-layer flip accounting and no llama.cpp reference. **No real qwen35moe file has been checked.** Not built: device prefill (prompts go token by token), speculation, slot files, sparse (QSA) attention beyond the dense limit; prefix reuse is built for the attention-only engines (S19-R101) and not for these recurrent ones (the IQ and Q2_0 embedding gathers are built, S19-R100).
- **G2c and G3a (not a backend):** typed GPU errors (`GpuError`: shape, buffer too big, validation, out of memory, device lost, map, unsupported) with context; constructors inside error scopes; device-loss state checked by every entry point; a shared activation arena per graph (measured at 2048 hidden, four layers: 251,632 bytes against 890,832 for four separate layers); `Stack`: N dense or MoE layers with mixed weight kinds, a Q6_K head and a device argmax, one submission and one small readback per token. Against the chained CPU reference over 24 teacher-forced tokens: greedy agreement 24/24, routing exact, worst end-to-end 4.9e-7 (no quant flip on any token; the flip-aware path is covered by the single-layer tests). Timing at 2048 hidden, four layers: device 1336 us wall and 975 us GPU per token, CPU chain 7394 us. Device loss is forced with `Gpu::destroy`, not a real driver fault. Process VRAM after dropped separate layers kept a ~72 MB plateau (cause not identified; no growth past a second cycle). Decision: ADR 0012.
- **G5 (partial, S19-R068..R074, ADR 0015):** `--device cpu|gpu|auto` on `serve` and `launch`, config `device.kind` and `device.vram_reserve_mib`. `auto` runs the device engine when it can and says why otherwise; `gpu` refuses to start with a named reason. `GpuBackedEngine` (feature `gpu`, not in the default build) serves plain greedy and sampled generation through the server's decode loop, the prompt fed token by token, no speculation; prefix reuse is built for the dense engines since S19-R101 and resets the recurrent ones; slot save/restore is built for the dense engines since S19-R103 (the recurrent ones refuse). `qwen35moe` and `qwen4exp` are refused (no device path). Tested on synthetic files only; the device output matches the CPU engine's greedy text on the test fixture. Not built: real files, device prefill, speed measurement.
- **G2b (not a backend):** device integer kernels for all twelve weight types with a CPU integer kernel (S19-R021..R034, ADR 0011): Q8_0, Q2_0 and IQ4_NL with Q8_0 activations; IQ2_S, IQ2_XXS, IQ3_XXS, IQ3_S, IQ1_M, IQ4_XS, Q4_K, Q5_K and Q6_K with a device Q8_K quantiser. Each kernel is within 5e-7 norm-wise of its CPU scalar kernel on the device's own quants (test bound 1e-5); twelve single-fault mutations, each caught and named; dense layer (all kinds, four shapes) and MoE layer (eleven kinds) tests pass. Bench (one process per kind, median of three rounds): on 2048x4096, 27% (IQ2_S) to 50% (Q5_K) of nominal bandwidth and 6x to 14x faster than the AVX2 CPU kernel on 32 threads; the 512x2048 expert-sized rows reach 6% to 17% (dispatch-bound). A flip-token sweep found IQ4_XS at 2.3e-2 on one flip token, above the 2e-2 bound, which is recorded and not hidden (ADR 0011, S19-R034). Nothing with a CPU integer kernel is missing from the device.

**Partial**

- S04 qwen4exp: QSA verified on the pack; remaining QSA gaps are tie order of a partial block and selected-cell sets, which are not compared.
- S06 speculation: prompt lookup (default off) implemented. MTP draft layer implemented and output-identical to plain greedy decoding on the real pack, but **not faster**: measured 3x slower on prose (26% accepted) and 6-22% slower on code (100% accepted) on the server. Draft-vocabulary subset (Part B) not implemented; its gate was not met.
- S08 expert placement: profile file and planner tested; not wired into any engine. S07 residency and expert cache are not in the engine.
- S10 prefix cache: LRU snapshots in `CpuEngine` (6 snapshots / 1 GiB per loaded model).
- S12 server: S12g (MCP client hub) implemented as an opt-in chat-completions feature (ADR 0006 amended; the web page is served, S21); forced `tool_choice` and streamed tool arguments (R012, R013) are done, Anthropic images are not.
- S13 config: implemented; lazy load and idle unload implemented; VRAM reserve implemented for the device engine (`device.vram_reserve_mib`, default 700); no HIP backend.
- S14 CLI: connect for omp / pi / Hermes / OpenClaw is print only (R014); `--write` and `--check` are refused (R015) because the upstream checkout does not give their config formats or wire shapes.
- S17 multi-arch: shared blocks passes 1-2 done; attention and linear arms still open.

**Stub, untested, or unmeasured**

- S18 vision: deferred.
- GPU: the wgpu spike is not a backend. No full-model GPU path, no comparison with upstream's HIP build, no GDN timing. Whether WGSL counts as non-Rust code under ADR 0002 is open for the maintainer.
- HIP backend (`strata-backend-hip`): not started.
- MTP: no speed gain on the real pack; acceptance is measured only on two short raw-id prompts and on the server prose/code runs, not on a representative real-text corpus.
- Real files not loaded for `qwen2moe`, `qwen3moe`, `mixtral`, or the `llama-bpe` tokenizer path (synthetic and vocabulary-level tests only).
- Dense `llama` is refused on purpose (`ArchError::DenseLlama`); it is not supported.
- Performance numbers are single measurements on this machine, not benchmarks.

**Honest open list**

1. S06-R021 with a draft distribution (MTP) and MTP coupled drafting (R020): not implemented. R021 for point-mass (lookup) drafts is opt-in through config `speculation.accept` (S13-R011) only, with no command-line flag; its speed effect is not measured (none expected).
2. S07-R005: KV resident window (`--kv-resident`) not implemented (needs a fast/host memory tier, M4).
3. S08-R013: adaptive expert tier (M4). S08-R016: `POST /v1/vram` elastic reserve.
4. S17c-U12: `qwen2moe` seed-dependent Q8_0 deviation from llama.cpp (one rounding flip at the output head, seeds 2 and 12). Cause established; not fixed; seed-12 fixture not added.
5. GPU backend beyond the spike: model loader and real files (S19 G3b), residency with a RAM fallback (G3c: the split, the loss replay and the free-VRAM retry are built; timing is measured on the real file, S19-R080), prefill and sampling on the device, the full-model comparison with the upstream HIP service, the real-file runs and the speed comparison (S19 G5 exit), and a real driver device-loss test.
6. MTP: slower than plain decoding on the real pack; acceptance on real text unmeasured.
7. No real file for `qwen2moe`, `mixtral`, or `llama-bpe` has been loaded and checked. `qwen3moe` (Qwen3-30B-A3B Q4_K_M) was run on the device (S19-R079, failing the cap, see the G4 bullet above); its CPU engine is not checked against llama.cpp on this file.
8. Connect apps omp / pi / Hermes / OpenClaw: print only; their config file formats and check shapes are unknown upstream, so write and check wait for a source.
9. Dense `llama` architecture unsupported (refused with a typed error).
10. SPM open items O7 (streaming leading space), O8 (BOS policy), O9 (equal-length literal order) need decisions; llama-bpe detokenize cleanup (O6) not implemented.
