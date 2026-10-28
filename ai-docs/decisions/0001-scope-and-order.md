# 0001: Docs-first; conformance oracle before code; engine last

Status: accepted.

**Context:** "Rewrite Strata in Rust" spans a ~250k-LOC GPU engine, a Python server, a CLI/TUI and a Tauri app. The user
chose to start with docs/plan only.

**Decision:** write the plan first. When implementation starts, order is: conformance harness (Phase 0) -> GGUF/tokenizer
-> server over the upstream engine -> CPU reference engine -> HIP backend -> offload/spec-decoding -> CLI/TUI -> app.

**Alternatives:** engine-first (hardest, no usable output for months); server+CLI only wrapping upstream (useful but not a
reimplementation of the core, so kept as an intermediate milestone only).

**Invalidated if:** upstream changes engine protocol drastically, or the user redefines the goal (e.g. wants only the
server/CLI).
