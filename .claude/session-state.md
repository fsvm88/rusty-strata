# Session state (crash-resume journal)

Updated (S19 G2, final: memory fixes, routing shader ordering, three-layer timing). HEAD `5c40d4b` (G1 committed there). The G2 work is **uncommitted, by request** (staged with `git add`, not committed). `scripts/ci.sh` exit 0 with a GPU adapter (554 passed, 21 ignored; spec coverage 337/347) and exit 0 with `STRATA_TEST_GPU=0` (GPU tests print SKIP). Attribution lines in the eventual commit: Co-Authored-By Claude Haiku 5.5.

**Uncommitted now:** S19 G2 MoE layer (`ai-docs/specs/S19-gpu-backend.md` G2 renumbering, R013-R020, results; `strata-gpu` `attn.rs` (shared attention half), `moe_layer.rs`, `ops.rs` MoE pipelines and runners, `route.wgsl`, `matvec_f32.wgsl`, `matvec_expert_q8.wgsl`, `swiglu_quant.wgsl`, `moe_combine.wgsl`, `layer.rs` refactor (G1 tests unchanged and green); tests `moe_ops.rs`, `moe_layer.rs`, `common/moe_ref.rs`; bench `bench_moe_layer`; ADR 0010; S11 R013, S08, architecture, both README indexes, glossary, CLAUDE.md state line).

**Resume with:** `scripts/ci.sh`, then read `ai-docs/README.md` ("Current state"), then pick from Open below.

## Current state
- Working: reference CPU engine for `qwen35moe`, `qwen4exp` (real files, verified vs llama.cpp), `qwen3moe`, `qwen2moe`, `mixtral` (synthetic files only); server (OpenAI Chat, Anthropic, Responses); `strata` CLI; AVX2 kernels; `strata-gpu`: spike kernels, the G1 dense device layer, and the G2 MoE device layer (test-only, not a backend; no model uses it).
- Not built: HIP backend, expert offload/cache (S08 planner only), KV resident window (S07-R005), adaptive expert tier, VRAM elastic reserve, TUI, connect apps omp/pi/Hermes/OpenClaw.

## Open (none blocked on the user unless marked)
- GPU (S19): G2 done (MoE layer, test-only). Next: G2b (IQ2_S with a device Q8_K quantiser, Q4_K/Q6_K, typed device-lost, typed wgpu validation errors), then G3 (residency with a RAM-mapped fallback; a real-expert-count memory test). Decision for the maintainer: whether WGSL counts as non-Rust code under ADR 0002 (still open; G1 and G2 add WGSL). S19-R001 and R002 have no direct test.
- GPU memory (S19-R020): two causes were found and fixed in `strata-gpu`: wgpu's default memory hint sub-allocates in power-of-two blocks (`Gpu::new` now requests `MemoryUsage`), and `write_buffer` staging stayed charged until the next submission (`Gpu::upload` now writes in 16 MiB chunks with an empty submit after each; these also apply to G1, re-measured unchanged). The final three-layer bench peaks at 1402 MB process VRAM (budget 1610 MB). An earlier three-layer run under the default hint exceeded the budget (card-wide VRAM 3.7 GB above baseline) and was not repeated before the fixes.
- S17c-U12: qwen2moe Q8_0 seed-dependent deviation (one rounding flip at the output head, seeds 2 and 12). Cause known; not fixed.
- MTP (S06): output-identical but slower than plain decoding on the real pack; acceptance on real text unmeasured. Part B (draft subset, adaptive length) not implemented, gate not met.
- S06-R020/R021 opt-in sampled speculation: not implemented (decision recorded in S06).
- SPM tokenizer (S02): O7 streaming leading space and O8 BOS policy need decisions (user); O9 equal-length literal order; no real Mixtral file run. llama-bpe detokenize cleanup (O6) not done.
- S11: whole-model 1-vs-N thread check and speed measurement not done (SIMD for the integer types is done).
- S04 QSA: remaining gaps are tie order of a partial block and selected-cell sets (not compared).
- S17 shared-block refactor (R002): attention and linear arms still open. More architectures (S17 R004) beyond the three: open.
- S14/S12: `launch` kv/parallel/mtp flags beyond `--kv`/`--lookup-draft`; connect apps omp/pi/Hermes/OpenClaw (formats unknown: upstream checkout lacks the code); S12 misc R013-R019 unverified.
- S15-R005/R007 telemetry records; S16-R007 data assets.

## Findings to remember
Routing in the device top-k follows `moe::top_k` (lower index on ties); the layer-level rule is a 1e-5 probability margin with counted flips (ADR 0010). qwen35moe gates delta-net with SiLU, qwen4exp with sigmoid; upstream `strata.service` on :8080 must never be restarted (it holds about 1.9 GB of VRAM on card1; the sysfs counter includes it, so use the per-process `drm-memory-vram` in fdinfo for attribution). Qwen3.8-35B-A3B-Distill-Q6_K.gguf in strata-eval/baseline is truncated; Swift pack (68 GB) > RAM (62 GB): first-touch paging dominates timings (64-token prefill 46.5 s, decode 0.87 tok/s).
