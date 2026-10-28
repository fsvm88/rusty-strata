# Session state (crash-resume journal)

Updated, goal mode (spec -> tests -> code, autonomous).

**Where we are:** Stage C under way. Cargo workspace (crates: strata-gguf, strata-tok, strata-template, strata-engine, strata-cli, xtask). `scripts/ci.sh` green. 76/183 spec requirement ids have tests (`cargo run -p xtask -- spec-coverage`).
**Done & verified:** S01 gguf (12 quant types bit-exact), S02 tokenizer, S03 chat template (minijinja), S05 sampler, S11 activation quantisation, **qwen35moe reference engine** (real Qwen3.6-35B-A3B IQ2_M at ~2.7 tok/s CPU; KL 4.6e-3 vs llama.cpp, same top-5) + `strata generate` CLI.
**Oracle tooling (scratch dir is NOT persistent):** rebuild llama.cpp fork per tools/README.md; dump_tensors.cpp, gen_*.c/py in tools/oracle. Env for heavy tests: STRATA_TEST_MODELS (Swift pack dir), STRATA_TEST_QWEN35 + STRATA_ORACLE_DUMPS (layer parity, --release).
**Done since:** strata-server (S12a text subset, 15 tests) + `strata serve --model GGUF --port N [--api-key K]` verified with curl on the real Qwen3.6-35B (non-stream + SSE). **Next steps:** (1) S12d tool calls (OutputParser `<tool_call><function=..>` incl. streaming) + `tool_choice`, then S12b Anthropic messages and S12c Responses (port from serve/test_server.py via S12-test-ledger.md); (3) qwen4exp layers (HC, QSA, PLE) on the Swift pack (64 GB; needs mmap/swap care); (4) config (S13), CLI launch/connect (S14), metrics (S15); (5) performance: Rust-only GPU kernel spike (ADR 0002), expert cache, speculation.
**Findings to remember:** qwen35moe gates delta-net with SiLU, qwen4exp with sigmoid; model-level parity is distributional (llama.cpp vs itself KL 2.2e-3); Qwen3.8-35B-A3B-Distill-Q6_K.gguf in strata-eval/baseline is truncated; upstream strata.service on :8080 must not be restarted.
