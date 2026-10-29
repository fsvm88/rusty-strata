# Session state (crash-resume journal)

Updated (goal mode: spec -> tests -> code, autonomous). Session ended on the user's request (out of tokens); everything below is committed. `scripts/ci.sh` green; spec-coverage 231/248 (`cargo run -p xtask -- spec-coverage`).

**Resume with:** `scripts/ci.sh`, then pick from "Open" below. Read `ai-docs/README.md` first; ADRs in `ai-docs/decisions/` (0006: MCP hub/web app out of scope).

**Done (all committed, details in the spec files' Status lines):**
- Engines: qwen35moe + qwen4exp reference CPU engines (real-model verified), batched prefill for both (bit-identical to token-by-token), KV formats f32/f16/int8/q4_0/k8v4 (`--kv`, `model.kv`), hparam validation, engine-panic recovery, prompt-lookup speculation (`--lookup-draft`, default off), expert profile + placement plan (S08 R001/R011), pure MoE placement-invariance test (R010, single layer), residency table (R012), pure replan after alloc failure (R015); none wired into the engine, uncommitted.
- Server: OpenAI chat, Anthropic Messages, Responses, tool calls + forcing, structured output (S12e), slots save/restore (real-model verified), metrics/props/slots, security guard, tracing request logs (`STRATA_LOG`), prefix cache, lifecycle, cached_tokens usage.
- CLI: serve/launch/doctor/models list|catalog|pull/connect (print, --write, --check)/config import/env, `--set KEY=VALUE`, exit codes + JSON errors.
- Fixtures: synthetic qwen35moe and qwen4exp (+PLE) models in `crates/strata-engine/tests/common`.

**Open (none blocked on the user):**
- MTP draft layer (S06 R010-R019): steps 1-4 done, UNCOMMITTED (ci.sh green). Step 4: `MtpDrafter` implements `Drafter` (round of R014, residual hook of R016 via `Decoder::feed_traced`), `serve --mtp PATH` / `launch --mtp PATH` / `model.mtp`, tests `strata-engine/tests/mtp_decode.rs`, `strata-server/tests/mtp.rs`, ignored real test `mtp_real.rs::greedy_text_with_the_real_draft_equals_plain_decoding` (greedy identical; acceptance 8/24 on two short raw-id prompts; MTP SLOWER than plain in both runs, 16.7-18.7 s vs 14.1-14.6 s). Measured on the server (S06 Measured paragraph): output identical, MTP not faster (prose 26% accepted, 3x slower; code 100%, 6-22% slower; draft rounds 6-9% of MTP decode). Part B (draft-vocab subset, adaptive length) NOT implemented: gate not met. Also UNCOMMITTED: `MtpStats::draft_ns`, `/metrics` spec_decode counters (were 0), `mtp::draft_head_report` (S17-R006, `tests/draft_head.rs`). NEXT: verify-window cost under MTP (not instrumented), the prompt-residual front-fill per prefill chunk, prefix reuse under MTP. Read S06 'Limits of step 4'.
- (QSA done, verified vs llama.cpp: see S04 spec; remaining QSA gaps: tie order of a partial block, selected-cell sets not compared.)
- S11 R010 partly done (UNCOMMITTED: AVX2 Q4_K/Q5_K/Q6_K/IQ4_XS/IQ2_XXS/IQ3_XXS in `strata-gguf/src/simd.rs`, ADR 0007; next: IQ2_S/IQ3_S/IQ1_M SIMD); R013 (GPU spike) remains; R011/R012/R014 done.
- GPU kernel spike (ADR 0002); integer dot kernels now cover Q4_K/Q5_K/Q6_K/IQ2_XXS/IQ3_XXS/IQ4_XS/IQ2_S/IQ3_S/IQ1_M/Q2_0 (Q8_0, IQ4_NL, floats still dequantise+dot); expert cache using the S08 plan, MTP draft layer (S06-R010+), sampled speculation modes.
- S17 shared-block refactor (R002: passes 1-2 done, uncommitted, ci.sh green; attention and linear arms still open), more architectures (R004), connect apps omp/pi/Hermes/OpenClaw (formats unknown: upstream checkout lacks the code), `launch` kv/parallel/mtp flags beyond `--kv`/`--lookup-draft`, S15-R005/R007 telemetry/records, S16-R007 data assets, S12 misc (R013-R019 unverified list in spec), S11 numerics tests.

**Findings to remember:** qwen35moe gates delta-net with SiLU, qwen4exp with sigmoid; upstream `strata.service` on :8080 must never be restarted; Qwen3.8-35B-A3B-Distill-Q6_K.gguf in strata-eval/baseline is truncated; Swift pack (68 GB) > RAM (62 GB): first-touch paging dominates timings (64-token prefill 46.5 s, decode 0.87 tok/s).
