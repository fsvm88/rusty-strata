# Session state (crash-resume journal)

Updated (goal mode: spec -> tests -> code, autonomous). Session ended on the user's request (out of tokens); everything below is committed. `scripts/ci.sh` green; spec-coverage 231/248 (`cargo run -p xtask -- spec-coverage`).

**Resume with:** `scripts/ci.sh`, then pick from "Open" below. Read `ai-docs/README.md` first; ADRs in `ai-docs/decisions/` (0006: MCP hub/web app out of scope).

**Done (all committed, details in the spec files' Status lines):**
- Engines: qwen35moe + qwen4exp reference CPU engines (real-model verified), batched prefill for both (bit-identical to token-by-token), KV formats f32/f16/int8/q4_0/k8v4 (`--kv`, `model.kv`), hparam validation, engine-panic recovery, prompt-lookup speculation (`--lookup-draft`, default off), expert profile + placement plan (S08 R001/R011), pure MoE placement-invariance test (R010, single layer), residency table (R012), pure replan after alloc failure (R015); none wired into the engine, uncommitted.
- Server: OpenAI chat, Anthropic Messages, Responses, tool calls + forcing, structured output (S12e), slots save/restore (real-model verified), metrics/props/slots, security guard, tracing request logs (`STRATA_LOG`), prefix cache, lifecycle, cached_tokens usage.
- CLI: serve/launch/doctor/models list|catalog|pull/connect (print, --write, --check)/config import/env, `--set KEY=VALUE`, exit codes + JSON errors.
- Fixtures: synthetic qwen35moe and qwen4exp (+PLE) models in `crates/strata-engine/tests/common`.

**Open (none blocked on the user):**
- NEXT: MTP draft layer per S06 R010-R019. Step 1 (Drafter trait) committed; step 2 done UNCOMMITTED (`forward_batch_all_residuals` S06-R015 with tests; `ExpertSet::rows_view` fused gate/up view, tests/expert_view.rs; ci.sh green). Step 3 done UNCOMMITTED: `strata_engine::mtp` (binder, cell, head, front-only catch-up, truncate), f64 reference oracle (S06-R018), synthetic F32 MTP fixture in tests/common, binder/cache/real-file tests; ci.sh exit 0. Next: step 4 = the S06-R014 round algorithm (truncate, front rows < a, full cell a, chain, first round) and the Drafter wiring (R016); then R017 state hash and the R019 real residual check. The real-file test is `#[ignore]` (run with `--release -- --ignored`).
- (QSA done, verified vs llama.cpp: see S04 spec; remaining QSA gaps: tie order of a partial block, selected-cell sets not compared.)
- S11 R010/R013 (SIMD parity, GPU spike) remain; R011/R012/R014 done.
- GPU kernel spike (ADR 0002); integer dot kernels now cover Q4_K/Q5_K/Q6_K/IQ2_XXS/IQ3_XXS/IQ4_XS/IQ2_S/IQ3_S/IQ1_M/Q2_0 (Q8_0, IQ4_NL, floats still dequantise+dot); expert cache using the S08 plan, MTP draft layer (S06-R010+), sampled speculation modes.
- S17 shared-block refactor (R002), more architectures (R004), connect apps omp/pi/Hermes/OpenClaw (formats unknown: upstream checkout lacks the code), `launch` kv/parallel/mtp flags beyond `--kv`/`--lookup-draft`, S15-R005/R007 telemetry/records, S16-R007 data assets, S12 misc (R013-R019 unverified list in spec), S11 numerics tests.

**Findings to remember:** qwen35moe gates delta-net with SiLU, qwen4exp with sigmoid; upstream `strata.service` on :8080 must never be restarted; Qwen3.8-35B-A3B-Distill-Q6_K.gguf in strata-eval/baseline is truncated; Swift pack (68 GB) > RAM (62 GB): first-touch paging dominates timings (64-token prefill 46.5 s, decode 0.87 tok/s).
