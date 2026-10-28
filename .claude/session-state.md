# Session state (crash-resume journal)

Updated (goal mode: spec rusty-strata autonomously; implement later).

**Where we are:** Stage A (specs). All 17 specs S01-S17 drafted (ai-docs/specs/), ADRs 0001-0005, process.md, stage-a-status.md (honest ledger of depth/gaps), stage-b-plan.md (workspace + oracle + first tests). Nothing implemented; no Cargo workspace yet.
**Oracle works:** llama.cpp fork built CPU-only in session scratchpad (recipe in tools/README.md); llama-tokenize == upstream python tokenizer on 39/39 strings; llama-debug runs qwen35moe (Qwen3.6-35B-A3B IQ2_M, strata-eval/baseline) in ~11 s and `--save-logits` works. Scratch build dir is NOT persistent across sessions (rebuild with the recipe).
**Key decisions:** no upstream engine dependency; qwen35moe first (M1), then qwen4exp (M2); CLI scope launch/connect/models/doctor; web UI + desktop app + vision + Windows/Mac/SYCL/tuning/updater dropped or deferred.
**Next steps (in order):**
1. Resolve gating questions in stage-a-status.md (S03 Jinja engine experiment, S02 Unicode differential, S04 build_attn_mha + rope yarn params, S11-O2 dot accumulation).
2. Write S12a (OpenAI chat wire spec) by reading test_server.py bodies per ai-docs/specs/S12-test-ledger.md; then S12b,c,d.
3. Deepen shallow specs on demand (S06 mtp.cpp, S07 session.cpp, S14 cli.py/connections.py).
4. Then Stage B: create Cargo workspace + xtask spec-coverage + first failing tests (order in stage-b-plan.md).
Facts worth remembering: qwen35moe test model file Qwen3.8-35B-A3B-Distill-Q6_K.gguf in strata-eval/baseline is TRUNCATED (515 MB). Upstream strata.service runs on :8080 (do not restart). User wants stability, error handling, lower memory, extensibility, AI-maintainability.
