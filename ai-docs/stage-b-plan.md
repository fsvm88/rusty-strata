# Stage B plan: test infrastructure and the first failing tests

Gate 2 per `process.md`. **Historical.** The workspace, `scripts/ci.sh` and `xtask spec-coverage` now exist and the oracle harnesses live in `tools/oracle/` (see its README). Only `xtask spec-coverage` was built of the xtask commands below (`fixtures`, `oracle-build`, `oracle-run` were not; `tools/oracle/build.sh` was not written, the recipe is in `tools/README.md`). Unchecked items below are the plan, not current gaps.

## Workspace (created when Stage B starts; crates added only when their first test lands)
```
Cargo.toml (workspace, resolver 2, edition 2024, rust-version pinned in rust-toolchain.toml)
scripts/ci.sh              # fmt --check, clippy -D warnings, test, spec-coverage
xtask/                     # cargo xtask {spec-coverage, fixtures, oracle-build, oracle-run}  (Rust, no Python in the toolchain)
crates/strata-gguf/        # S01      tests/: container, geometry, dequant vs fixtures
crates/strata-tok/         # S02
crates/strata-template/    # S03
crates/strata-engine/      # S04-S10 (model, state, sampler, spec, caches) + CPU reference backend module
crates/strata-server/      # S12, S15 (axum), Engine trait + MockEngine
crates/strata-config/      # S13
crates/strata-cli/         # S14
testdata/<area>/*.json|bin + *.provenance.json
tools/oracle/              # C/C++ and shell glue to build/run llama.cpp-fork oracle in scratch (dev-only, not shipped)
```
Dev-only tooling may use Python/C++ for *generating* fixtures (the oracles are Python/C++); shipped code is Rust. Generators are committed with their exact commands.

## `xtask spec-coverage`
Parses `ai-docs/specs/*.md` for `**Sxx-Rnnn**` IDs and `// covers Sxx-Rnnn` (or `#[covers("...")]` attribute macro) in tests; prints a table: requirement → test count; exit non-zero in CI only for requirements marked `required-for: M0|M1` (milestone tag added to the spec line). Missing IDs and typos fail.

## Order of first tests (all must fail first, then pass with code)
1. **S01** container parser on a synthetic writer + the real Swift shard headers (`needs-pack`); geometry census test (the 1,255-tensor check); Q8_0/Q6_K/IQ4_NL/IQ4_XS/Q2_0 dequant bit-exact vs ggml C reference vectors.
2. **S02** tokenizer: reference corpus from `strata_tokenizer.py` + `llama-tokenize`, Unicode-class differential, detokenizer cases.
3. **S05** Philox known answers; sampler chain cases (port `sampler_parity` scenarios in numpy f64 + the penalty/top-p/min-p edge table).
4. **S03** golden templates (10 cases) + generated corpus.
5. **S04 ops** on tiny random weights: hc_mix/hc_combine, gated rms, DeltaNet step vs chunk, conv state, MoE router, PLE hash (use `ple_oracle_vectors.inc` cases), IMRoPE angles, QSA top-k vs dense when n_kv<=top_k.
6. **S12** mock-engine server tests: port the first 60 of `test_server.py` (chat/messages basic, stop strings, errors, SSE shape) + `test_chunked_body`, `test_security`.
7. **S13/S15** config validation tables, Prometheus golden.
8. **M1 model-level** (needs `qwen35moe` model + oracle): layer-by-layer tensor dumps from llama.cpp fork vs our CPU engine; greedy 32-token continuation parity.

## Oracle tooling tasks
- [x] Scratch build of llama.cpp fork (CPU, Ninja): `llama-debug llama-completion llama-tokenize` built and working; recipe in `tools/README.md`.
- [ ] `tools/oracle/build.sh` (copy tree → scratch → cmake → ninja `llama-debug llama-completion llama-tokenize`), idempotent.
- [x] Model-level logits fixtures are producible: `llama-debug ... --save-logits --logits-output-dir DIR` (verified on qwen35moe).
- [ ] Tensor dump harness (full precision needs a custom C++ eval-callback tool; `llama-debug --verbose` only prints abbreviated values + sum): use `llama-debug` (eval callback) to dump named intermediate tensors (`hc_mixed`, `linear_attn_out`, `ffn_moe_out`, `result_norm`, ...) for a prompt; the fork's `cb(...)` names in `qwen4exp.cpp`/`qwen35moe.cpp` are the stable handles.
- [ ] Fixture format: `.npy`-like raw f32 with a JSON header (shape, dtype, tensor name, layer, token range) + provenance.
- [ ] Python generator for numpy f64 op references (dev-only).

## Risks
- Memory: Swift pack 64 GB vs 50 GB budget: oracle runs of qwen4exp rely on mmap + swap (slow); keep qwen4exp model-level fixtures tiny (a handful of tokens) and generate once.
- Our reference CPU engine speed on 35B: expect single-digit tokens/s at best; fixtures must be few-token.
