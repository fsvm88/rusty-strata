# ai-docs index

Status: **planning only, no code.** Everything below describes intent unless marked otherwise.

- [vision.md](vision.md): what "pure-Rust Strata" means, goals, non-goals
- [architecture.md](architecture.md): target structure (aspirational) next to the upstream map (surveyed)
- [roadmap.md](roadmap.md): phased plan with exit criteria
- [glossary.md](glossary.md): terms
- [process.md](process.md): spec -> tests -> code gates
- [specs/README.md](specs/README.md): spec backlog S01-S18 and status
- [research/qwen4exp-findings.md](research/qwen4exp-findings.md): first-target model architecture facts
- [decisions/](decisions/): ADRs (0001 scope/order, 0002 purity, 0003 scope update: no app, no upstream runtime dep, any MoE; 0004 milestones + CLI scope; 0005 test oracles/fixtures; 0006 MCP/web app out of scope; 0007 scoped `unsafe` for AVX2 kernels; 0008 Mixtral is llama with experts; 0009 GPU spike: wgpu/WGSL, optional `strata-gpu` crate, spike result only)
- [research/upstream-survey.md](research/upstream-survey.md): what upstream contains, sizes, risks (measured by `wc`, not by reading every file)
