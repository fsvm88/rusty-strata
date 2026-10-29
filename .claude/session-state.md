# Session state (crash-resume journal)

Updated (goal mode: spec -> tests -> code, autonomous). `scripts/ci.sh` green; spec-coverage 197/245 (`cargo run -p xtask -- spec-coverage`).

**Resume with:** `scripts/ci.sh`, then pick from "Open" below. Read `ai-docs/README.md` first; ADRs in `ai-docs/decisions/` (0006: MCP hub/web app out of scope).

**Done (all committed, details in the spec files' Status lines):**
- Engines: qwen35moe + qwen4exp reference CPU engines (real-model verified), batched prefill for both (bit-identical to token-by-token), KV formats f32/f16/int8/q4_0/k8v4 (`--kv`, `model.kv`), hparam validation, engine-panic recovery, prompt-lookup speculation (`--lookup-draft`, default off), expert profile + placement plan (S08 R001/R011, unused by engine).
- Server: OpenAI chat, Anthropic Messages, Responses, tool calls + forcing, structured output (S12e), slots save/restore (real-model verified), metrics/props/slots, security guard, tracing request logs (`STRATA_LOG`), prefix cache, lifecycle, cached_tokens usage.
- CLI: serve/launch/doctor/models list|catalog|pull/connect (print, --write, --check)/config import/env, `--set KEY=VALUE`, exit codes + JSON errors.
- Fixtures: synthetic qwen35moe and qwen4exp (+PLE) models in `crates/strata-engine/tests/common`.

**Open (none blocked on the user):**
- qwen4exp QSA beyond 2051 cells (S04-R060): specified but indexer tensor names/rope dims unverified and no persistent oracle (the llama.cpp fork build in scratch is gone: rebuild per tools/README.md, then dump indexer scores). Until then contexts past the dense limit are refused with a clear error (not approximated).
- S11 R010/R013 (SIMD parity, GPU spike) remain; R011/R012/R014 done.
- GPU kernel spike (ADR 0002) (hardware telemetry for /metrics is done), expert cache using the S08 plan, MTP draft layer (S06-R010+), sampled speculation modes.
- S17 shared-block refactor (R002), more architectures (R004), connect apps omp/pi/Hermes/OpenClaw (formats unknown: upstream checkout lacks the code), `launch` kv/parallel/mtp flags beyond `--kv`/`--lookup-draft`, S15-R005/R007 telemetry/records, S16-R007 data assets, S12 misc (R013-R019 unverified list in spec), S11 numerics tests.

**Findings to remember:** qwen35moe gates delta-net with SiLU, qwen4exp with sigmoid; upstream `strata.service` on :8080 must never be restarted; Qwen3.8-35B-A3B-Distill-Q6_K.gguf in strata-eval/baseline is truncated; Swift pack (68 GB) > RAM (62 GB): first-touch paging dominates timings (64-token prefill 46.5 s, decode 0.87 tok/s).
