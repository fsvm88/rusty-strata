# Stage A status (specification) —

> **Update (same day, later): Stage B/C have started.** Implemented and tested so far: `strata-gguf` (S01, 12 quant types bit-exact vs ggml, container, split sets, real Swift pack census), `strata-tok` (S02, 742-case corpus incl. real 248k vocab, all-code-point Unicode scan), `strata-template` (S03, 108 cases byte-identical to jinja2 on two real templates), `strata-engine` (S05 sampler; S11 activation quantisers; reference CPU engine for **qwen35moe** verified against llama.cpp on the real Qwen3.6-35B-A3B model: next-token KL 4.6e-3, identical top-5, 2.7 tok/s), `strata-cli` (`strata generate`, `strata serve`), `strata-server` (S12a: OpenAI chat completions stream/non-stream, reasoning split, stop strings, token budget, validation, forged-token protection, template refusal, FIFO, cancel on disconnect, auth, health/models; 15 tests over a scripted MockEngine, plus a manual run against the real Qwen3.6-35B model: correct answers, SSE, usage). `scripts/ci.sh` (fmt, clippy -D warnings, tests, spec coverage) is green; 100 of 201 requirement ids have tests. Also done: S12d tool calls (real model emits a correct `get_weather(city=Paris)` call through `strata serve`), chunked prefill (bit-identical to sequential), synthetic tiny qwen35moe fixture + public GGUF writer. Anthropic Messages (stream/non-stream, thinking, tool_use, stop reasons, count_tokens, billing-stamp pinning; 10 tests) is done too. **qwen4exp (the flagship Swift 1.5 IQ2_XS pack) now runs end to end in pure Rust**: HC, PLE, sigmoid-gated delta net, MoE, HC head; 48 layers x 5 tokens in ~7 s; same top-5 as llama.cpp (KL 1.6e-2, inside llama.cpp's own noise floor 2.6e-2); `strata generate` on the pack gives "The capital of France is Paris..." at ~0.8 tok/s (CPU reference). Not started: QSA sparse attention (contexts > 2051 cells), MTP, qwen4exp batch prefill, Responses API (S12c), forced tool_choice, streamed tool arguments, config (S13), HIP/GPU backends, speculation, caches, packs/download, CLI `launch`/`connect`.

All 17 specs are **drafted** (none *reviewed/accepted* yet). 169 distinct requirement IDs exist. This page is the honest ledger: depth, risk, and what blocks acceptance.

| Spec | Depth | Evidence base | Biggest gap / risk | Blocks |
| --- | --- | --- | --- | --- |
| S01 GGUF + quants | deep | real files, ggml reference, geometry verified on 1,255 tensors | Q4_K/Q5_K/IQ3_XXS etc. for qwen35moe (M1); grid tables must be extracted | M0 |
| S02 Tokenizer | deep | upstream Python reference + pack measurements | Unicode-class drift (Rust vs Python `regex` vs llama.cpp) | M0 |
| S03 Chat template | medium | pack template read in full, golden cases | Jinja engine choice; which template made the goldens | M0 |
| S04 qwen4exp forward | deep | llama.cpp-fork graph builder read in full; shapes verified vs GGUF | `build_attn` internals unread; Strata's own numerics (BF16 HC) vs reference graph | M1/M2 |
| S05 Sampling | deep | CUDA sampler source (chain, Philox, penalties) | top-k tie rule, NaN rules | M0 |
| S06 Speculation | shallow-medium | headers + docs; invariants clear | MTP `h`/`e` shapes; no source body read | M3 |
| S07 KV/state | shallow | sizes computed from shapes | KV quant layouts; checkpoint contents | M2/M3 |
| S08 Experts | shallow | profile format verified; docs | adaptive tier, CPU pool details | M3 |
| S09 Prefill | shallow | docs only | — | M3 |
| S10 Conv cache | shallow | docs only | checkpoint contents | M3 |
| S11 Backend/numerics | medium | ggml traits + upstream parity names | tolerance values unmeasured | M0 |
| S12 Server API | medium (master) | handler code + 559-test inventory | sub-specs S12a-h unwritten; wire shapes of Anthropic/Responses unspecified | M1 |
| S13 Config | medium | runconfig.py read in full | env switch inventory | M1 |
| S14 CLI | shallow | docs only, Python unread | outputs/state layout | M1 |
| S15 Observability | medium | prometheus.py read in full; /metrics,/status,/props,/slots implemented + mock-tested (7/10) | telemetry.py unread; not run against a real model | M1 |
| S16 Packs/catalog | shallow-medium | real pack inspected | first-load cost without pack | M1 |
| S17 Multi-arch | medium | llama.cpp fork survey | LayerPlan genericity | M1 (qwen35moe) |

## Open questions that gate Stage B work (resolve first)
1. **Oracle build works — YES.** llama.cpp fork builds CPU-only (`llama-debug`, `llama-completion`, `llama-tokenize`; recipe in `tools/README.md`) and `llama-tokenize` agrees with upstream's Python tokenizer on 39/39 strings (S02). **Forward pass verified for `qwen35moe`:** `llama-debug -m Qwen3.6-35B-A3B-UD-IQ2_M.gguf -p "The capital of France is" -n 1 --save-logits` runs in ~11 s on this CPU and writes full-precision logits (248,320 f32; top-1 ` Paris` 16.91, then ` a`, ` the`, ` one`) plus abbreviated per-tensor prints for every graph node (`--verbose --tensor-filter REGEX`); full-precision intermediate dumps need a small custom eval-callback program (Stage B task). `qwen4exp` (64 GB) run not yet attempted.
2. **S03-O1/O2** template engine + golden provenance → decide by running minijinja vs Python on the corpus (first Stage B experiment).
3. **S02-O1/O2** Unicode drift measurement (first Stage B experiment).
4. **S04 `build_attn_mha`** and rope yarn parameters: read before writing S04 tests.
5. **S11-O2** vec_dot accumulation order: measure llama.cpp generic vs AVX2 on real tensors.
6. **S12 sub-specs**: write S12a (OpenAI chat) first; it is the most-used surface.

## Acceptance procedure (Gate 1 → Gate 2)
For each spec: (a) re-read for testability: every requirement has an observable check; (b) resolve or explicitly defer every `[UNVERIFIED]`/open question; (c) mark `reviewed`; (d) a second pass (fresh context, ideally a different model) tries to find contradictions with the source — findings recorded; (e) mark `accepted`. Because the repo is solo, "review" = this self-check plus the user's skim of the status table; do not block Stage B on S06-S10/S14-S16 (M3+ / later).
