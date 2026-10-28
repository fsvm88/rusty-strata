# Session state (crash-resume journal)

: Decisions in ADR 0003 (no app; CLI yes; first target Swift IQ2_XS; NO upstream engine runtime dep; any MoE).
Process = spec -> tests -> code (ai-docs/process.md). Currently in **Stage A (specs)**; backlog in ai-docs/specs/README.md.
Done: S01 partially surveyed (tensor types), S04 surveyed from GGUF header (research/qwen4exp-findings.md).
Next: write S01 (GGUF + quants), then S02, S03, then S04 deep-dive reading src/core/layer.cpp + kernels + paper.
Notes: GGUFs at /var/lib/strata/Strata-data/models/swift-IQ2_XS (shard 2 not parsed yet); smaller test GGUFs in strata-eval/baseline.
Local upstream checkout lacks strata_cli/ -> fetch via GitHub MCP for S14.
