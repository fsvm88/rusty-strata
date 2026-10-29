# Session state (crash-resume journal)

Updated (docs honesty pass). HEAD `84d083d` at the start of the pass; the working tree was clean then, so every code change is committed. `scripts/ci.sh` exit 0 (541 tests passed, 19 ignored; spec coverage 319/327 requirement IDs).
**Uncommitted now:** this docs pass only (`CLAUDE.md` State line, `ai-docs/README.md`, `architecture.md`, `roadmap.md`, this file). No code changed.

**Resume with:** `scripts/ci.sh`, then read `ai-docs/README.md` ("Current state"), then pick from Open below.

## Current state
- Working: reference CPU engine for `qwen35moe`, `qwen4exp` (real files, verified vs llama.cpp), `qwen3moe`, `qwen2moe`, `mixtral` (synthetic files only); server (OpenAI Chat, Anthropic, Responses); `strata` CLI; AVX2 kernels; `strata-gpu` wgpu spike (not a backend).
- Not built: HIP backend, expert offload/cache (S08 planner only), KV resident window (S07-R005), adaptive expert tier, VRAM elastic reserve, TUI, connect apps omp/pi/Hermes/OpenClaw.

## Open (none blocked on the user unless marked)
- S17c-U12: qwen2moe Q8_0 seed-dependent deviation (one rounding flip at the output head, seeds 2 and 12). Cause known; not fixed.
- MTP (S06): output-identical but slower than plain decoding on the real pack; acceptance on real text unmeasured. Part B (draft subset, adaptive length) not implemented, gate not met. Next: verify-window cost under MTP, prompt-residual front-fill per prefill chunk, prefix reuse under MTP.
- S06-R020/R021 opt-in sampled speculation: not implemented (decision recorded in S06).
- GPU: spike only (ADR 0009). Decision for the maintainer: whether WGSL counts as non-Rust code under ADR 0002. Not done: full model, HIP comparison, GDN timing.
- SPM tokenizer (S02): O7 streaming leading space and O8 BOS policy need decisions (user); O9 equal-length literal order; no real Mixtral file run. llama-bpe detokenize cleanup (O6) not done.
- S11: whole-model 1-vs-N thread check and speed measurement not done (SIMD for the integer types is done).
- S04 QSA: remaining gaps are tie order of a partial block and selected-cell sets (not compared).
- S17 shared-block refactor (R002): attention and linear arms still open. More architectures (S17 R004) beyond the three: open.
- S14/S12: `launch` kv/parallel/mtp flags beyond `--kv`/`--lookup-draft`; connect apps omp/pi/Hermes/OpenClaw (formats unknown: upstream checkout lacks the code); S12 misc R013-R019 unverified.
- S15-R005/R007 telemetry records; S16-R007 data assets.

## Findings to remember
qwen35moe gates delta-net with SiLU, qwen4exp with sigmoid; upstream `strata.service` on :8080 must never be restarted; Qwen3.8-35B-A3B-Distill-Q6_K.gguf in strata-eval/baseline is truncated; Swift pack (68 GB) > RAM (62 GB): first-touch paging dominates timings (64-token prefill 46.5 s, decode 0.87 tok/s).
