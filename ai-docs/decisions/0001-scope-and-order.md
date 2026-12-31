# 0001: Docs first, conformance oracle before code, engine after the host layers

Status: accepted. Scope was narrowed by [0003](0003-scope-update.md).

**Context:** rewriting Strata in Rust covers a large GPU engine, a Python server, a CLI/TUI and a Tauri app.

**Decision:** write the plan first, then build a conformance harness, GGUF and tokenizer, server, CPU reference engine,
device engine, offload and speculative decoding, CLI. The desktop app is out (0003).

**Alternatives:** engine first (hardest, no usable output for a long time); server and CLI wrapping upstream only (useful,
but not a reimplementation of the core).

**Invalidated if** upstream changes its engine protocol drastically, or the goal changes (for example only the server and
CLI are wanted).
