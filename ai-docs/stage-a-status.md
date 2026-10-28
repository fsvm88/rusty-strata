# Stage A status (specification) —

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
| S15 Observability | medium | prometheus.py read in full | telemetry.py unread | M1 |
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
