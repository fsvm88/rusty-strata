# rusty-strata

Pure-Rust reimplementation of https://github.com/Niko1221/Strata (MIT), a local LLM engine + server + CLI + app.
Solo personal/research repo. Global defaults in `~/.claude/CLAUDE.md` apply (ai-docs convention, Rust CI, small commits).

- **State:** a working CPU reference engine, server and CLI for five architectures (`qwen3moe`, `qwen2moe`, `mixtral`, `qwen35moe`, `qwen4exp`), each with real-file evidence against llama.cpp (the `qwen2moe` Q8_0 reference is bit-identical to it); OpenAI Chat, Anthropic Messages and Responses APIs, MCP client and server, web app, logging and metrics, `strata bench|tune|update|monitor`. Spec coverage 554 of 564 requirement IDs with tests (`cargo run -q -p xtask -- spec-coverage`); `scripts/ci.sh` exit 0 at the HEAD. 9 crates + `xtask`.
  - Optional device paths, both layer-split with the CPU taking the rest and the head: `strata-gpu` (wgpu/WGSL, feature `gpu`, `--device cpu|gpu|auto`; ADRs 0009-0018) and `strata-hip` (HIP/ROCm on gfx1201, feature `hip`, `--device hip`; ADR 0019, per-expert placement ADR 0021 stages 1-4, stage 5 in-place `/v1/vram` resize built). Without `hipcc` the HIP crate builds a stub and `--device hip` refuses with `NotBuiltHip`.
  - Real-file device runs use the test VRAM cap (12 GB); much of the HIP and expert-placement evidence is synthetic only. Every number, the per-feature limits and the open list are in `ai-docs/README.md` ("Current state") and the ADRs; do not restate them here.
  - `gpt-oss` runs on the CPU engine only (S17e, synthetic oracle plus one real 20b file against llama.cpp, `gpt-4o` pre-tokenizer and Harmony template checked without a real vocabulary; ADR 0024), `deepseek2` (V2/V3) likewise (S17f; real DeepSeek-Coder-V2-Lite checked, V3 not), with the `deepseek-llm|coder|v3` pre-tokenizers (S02-R048; real vocabularies checked for llm and coder only); `deepseek32` (V3.2, S17g, same module; indexer checked on a real 4-layer file) and `deepseek4` (V4, S17h; real V4-Flash file checked on five tokens) and `deepseek41` (V4.1, S17i, against llama.cpp master; real 233 GB file runs; 600 tokens checked against llama.cpp) likewise. Not built: vision (S18, out of scope for now, ADR 0023); upstream `STRATA_*` switches beyond the nine honoured (`strata env --upstream` lists all 522 with their class, S13-R012).
  - Read `ai-docs/README.md` first; resume from `.claude/session-state.md`.
- Upstream reference checkout (read-only, older source-install revision): `/var/lib/strata/strata`. Do not edit it.
  Upstream runs as `strata.service` on testbox; do not stop/restart it for experiments.
- Honesty rule: mark every stub/untested/unmeasured claim as such in the docs.
- Upstream is MIT: keep attribution and the LICENSE notice when porting code or kernels.
