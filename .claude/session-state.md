# Session state (crash-resume journal)

: Decisions in ADR 0003 (no app; CLI yes; first target Swift IQ2_XS; NO upstream engine runtime dep; any MoE).
Process = spec -> tests -> code (ai-docs/process.md). Currently in **Stage A (specs)**; backlog in ai-docs/specs/README.md.
Done: S01-S04 drafted (ai-docs/specs). Goal mode: keep specifying S05..S17 autonomously.
Next: S05 sampling, S06 spec decoding/MTP, S07 KV/state, S08 expert offload, S09 prefill, S10 conv cache, S11 backend/numerics, S12 server, S13 config, S14 CLI, S15 obs, S16 packs, S17 multi-arch. Key upstream refs: third_party/llama.cpp/src/models/qwen4exp.cpp (graph), serve/*.py (server).
Notes: GGUFs at /var/lib/strata/Strata-data/models/swift-IQ2_XS (shard 2 not parsed yet); smaller test GGUFs in strata-eval/baseline.
Local upstream checkout lacks strata_cli/ -> fetch via GitHub MCP for S14.
