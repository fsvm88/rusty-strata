# S17: Multi-architecture strategy ("any MoE")

Status: **drafted** (test status: R001 and R003 have tests, R005 partly, R007 covered; R002 and R006 open, see Requirements). R001 registry implemented (`strata_engine::arch::Arch`, no silent fallback: previously any unknown architecture was loaded as qwen35moe); `qwen35moe` implemented and verified (M1 reference engine, see S04/S11). Crate target: `strata-engine` (`arch/` modules).

## Purpose
Support more than `qwen4exp` without turning the engine into a pile of special cases, and pick the order in which architectures arrive.

## Sources studied
`third_party/llama.cpp/src/models/` (156 files; MoE-relevant names listed below), `qwen35moe.cpp` (741 lines, skimmed: standard per-layer RMS norms + `output_norm`, no hyper-connections/indexer/PLE, same DeltaNet/rope/shared-expert structure as `qwen4exp`), `qwen4exp.cpp`, headers of two local GGUFs (`strata-eval/baseline`).

## Facts
- Local test models: `Qwen3.6-35B-A3B-UD-IQ2_M.gguf` (11.5 GB, arch `qwen35moe`, 40 layers, d=2048, 256 experts/8 used, expert FFN 512, 30 recurrent + 10 attention layers, 16 heads/2 kv, same tokenizer (`qwen35` pre, 248,320 tokens), same IMRoPE sections) fits RAM; `Qwen3.8-35B-A3B-Distill-Q6_K.gguf` is **truncated (515 MB)**, unusable.
- `qwen35moe` ⊂ `qwen4exp` in structure: qwen4exp = qwen35moe with (a) hyper-connections replacing pre/post norms, (b) QSA sparse attention on attention layers, (c) PLE n-gram embedding on one layer, (d) 512 experts/10 used.
- MoE-capable archs in the llama.cpp fork (candidates, in rough popularity order): qwen3moe, qwen2moe, qwen3next, qwen35moe, qwen3vlmoe (text part), mixtral (llama arch + experts), deepseek2/3/32/4 (MLA attention), gpt-oss (`openai-moe`), olmoe, granitemoe, phimoe, glm4-moe, minimax-m2/m3, hunyuan-moe, ernie4-5-moe, bailingmoe/2/3, dots1, kimi-linear, lfm2moe, grovemoe, nemotron-h-moe, exaone-moe, step35, afmoe, cohere2moe, smallthinker. Not triaged individually.

## Requirements
- **S17-R001 Arch registry:** `general.architecture` string → `ArchSpec { hparams_loader, tensor_map, graph_builder, tokenizer_pre, chat_template_hints }`. Unknown architecture ⇒ clear error listing supported ones (no silent fallback).
- **S17-R002 Shared building blocks** (**open**: most listed blocks are not separate shared blocks yet, e.g. rope has only the text kind and no yarn; no test tags this id) (each specified once, tested once, reused): `rms_norm`, `rope(kind: normal|neox|mrope|imrope, yarn params)`, `attention(gqa, qk_norm, gate, sliding_window?, sinks?)`, `mla` (later), `gated_delta_net`, `moe(router: softmax|sigmoid|sqrt_softplus, bias, groups, norm_topk, scale; experts: swiglu|…; shared expert (+gate))`, `hyper_connection`, `qsa_indexer`, `ple`, `ffn_dense`. An architecture = a list of layer kinds wired from these blocks by data (`LayerPlan`), not bespoke code, as far as possible.
- **S17-R003 Tensor naming/shape contract** per arch derived from the fork's `load_arch_tensors` (as done in S04 for qwen4exp), with validation: missing required tensor ⇒ error naming it; shape mismatch ⇒ error; unexpected extra tensors ⇒ warning. **Partly implemented:** missing-tensor/shape errors and `Hparams::validate` (zero/inconsistent hyperparameters are errors, not panics; qwen35moe and qwen4exp; extra-tensor warning not done).
- **S17-R004 Order of arrival (decision, ADR 0004):** M0 synthetic tiny models for every block; M1 `qwen35moe` (real model: Qwen3.6-35B-A3B IQ2_M, on disk); M2 `qwen4exp` (target); M3 `qwen3moe`/`qwen2moe`/`mixtral` (plain attention + MoE, high user value, little new code); M4 `deepseek2/3` (MLA) and `gpt-oss`; then by demand. Each new arch requires: a spec delta (graph, tensors, hparams), op-level and model-level oracle vectors, and a GGUF fixture (real small model or synthetic).
- **S17-R005 Tokenizers:** **Partly implemented:** only `gpt2` + `qwen35` exists. `Tokenizer::from_gguf` rejects any other `model` or `pre` with a typed error naming it (tests: `strata-tok/tests/registry.rs`). No multi-`pre` registry yet; SPM and the other `pre` values are not started. Spec text: registry by `tokenizer.ggml.model` + `pre`: `gpt2/qwen35` (S02), then `gpt2` with other `pre` (llama3, deepseek, …), then SPM/`llama` (Mixtral). Chat templates are data (S03) — no per-arch code except probe-able capabilities.
- **S17-R006 MTP / speculative** only where the GGUF carries a draft head; otherwise prompt-lookup drafting only. **Open:** no draft-head detection or API exists (`--mtp on` is refused by the CLI as not implemented, S06-R010); nothing to test yet.
- **S17-R007 Quant types** (**covered by tests**, `strata-engine/tests/quant_types.rs`: the 15 S01 types have spec geometry, zero-block dequant and product paths; other ids give `UnknownType` naming the id). Spec text: supported grow with the packs we meet (S01 list is the Swift set; Qwen3.6 IQ2_M uses Q4_K(12), Q5_K(13), Q6_K(14), IQ3_S? (18=IQ3_XXS), IQ2_XXS(16), IQ4_XS(23) per the tensor census of that file — S01 must add Q4_K, Q5_K, IQ3_XXS dequant + dots when M1 starts).

## Test plan
Per-arch conformance: hparams parse golden; tensor-map validation (good and broken GGUFs, synthetic); graph build smoke; model-level oracle (llama.cpp-fork CPU build in scratch, same GGUF) top-1 agreement; sampling of `LayerPlan` property tests (shapes consistent for random valid hparams).

## Open questions
O1 How generic can `LayerPlan` get before it becomes an interpreter slower than hand-written graphs (decide by benchmark at M3). O2 Vision/audio towers: out of scope (S18 deferred). O3 Licensing of per-arch reference code: all references are MIT llama.cpp; keep attribution.
