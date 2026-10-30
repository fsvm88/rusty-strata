# rusty-strata

Pure-Rust reimplementation of https://github.com/Niko1221/Strata (MIT), a local LLM engine + server + CLI + app.
Solo personal/research repo. Global defaults in `~/.claude/CLAUDE.md` apply (ai-docs convention, Rust CI, small commits).

- **State: a working CPU reference engine, server and CLI; GPU is a spike plus G1 (dense device layer), G2 (MoE device layer), G2b (integer matvec kernels for all twelve weight types with a CPU integer kernel, Q8_0 or Q8_K activations quantised on the device; nothing with a CPU integer kernel is missing), and G2c/G3a (typed errors and device-loss state, a shared activation arena, an N-layer stack with a head and a device argmax in one submission per token), test-only, spec S19; not a backend.** Implemented and tested: CPU reference engine for `qwen35moe` and `qwen4exp` (real files, verified against llama.cpp), `qwen3moe`, `qwen2moe` and `mixtral` (synthetic files verified against llama.cpp; no real file loaded yet); server with OpenAI Chat, Anthropic Messages and Responses APIs; `strata` CLI; AVX2 integer kernels; optional wgpu crate `strata-gpu` (spike kernels; the G1 device graph with one dense layer; the G2 MoE layer, with routing tested against the engine's top-k and a tie margin, ADR 0010; not a backend). 8 crates + `xtask`; 572 tests passing, 25 ignored (`cargo test --workspace`); spec coverage 360/373 requirement IDs (`scripts/ci.sh` exit 0 with a GPU adapter and with `STRATA_TEST_GPU=0`). Partial, stub and open items are listed in `ai-docs/README.md` ("Current state"). Read `ai-docs/README.md` first; resume from `.claude/session-state.md`.
- Upstream reference checkout (read-only, older source-install revision): `/var/lib/strata/strata`. Do not edit it.
  Upstream runs as `strata.service` on testbox; do not stop/restart it for experiments.
- Honesty rule: mark every stub/untested/unmeasured claim as such in the docs.
- Upstream is MIT: keep attribution and the LICENSE notice when porting code or kernels.
