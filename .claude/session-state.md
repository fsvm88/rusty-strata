# Session state (crash-resume journal)

: Decisions in ADR 0003 (no app; CLI yes; first target Swift IQ2_XS; NO upstream engine runtime dep; any MoE).
Process = spec -> tests -> code (ai-docs/process.md). Currently in **Stage A (specs)**; backlog in ai-docs/specs/README.md.
Done: S01, S02 drafted (ai-docs/specs). S04 surveyed from GGUF header only.
Next: S03 chat template (serve/chat_template.jinja, chat_golden.json), then S04 deep dive. Scratch scripts live in session scratchpad; recreate under tools/ in Stage B.
Notes: GGUFs at /var/lib/strata/Strata-data/models/swift-IQ2_XS (shard 2 not parsed yet); smaller test GGUFs in strata-eval/baseline.
Local upstream checkout lacks strata_cli/ -> fetch via GitHub MCP for S14.
