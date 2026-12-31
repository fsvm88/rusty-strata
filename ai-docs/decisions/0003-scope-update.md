# 0003: Scope (narrows 0001)

Status: accepted (user decisions).

**Context:** 0001 included the desktop app and a phase that drove the upstream engine.

**Decision:**
1. No desktop app (no Tauri or Node host). The terminal CLI is in scope.
2. First parity target: Swift 1.5 IQ2_XS (`qwen4exp`). The file is no longer on this machine.
3. No runtime dependency on the upstream engine binary. Upstream is a test oracle only, never linked or spawned by
   shipped code. The server is testable with a scripted mock engine behind an engine trait.
4. Any MoE model is in scope. Model code is driven by GGUF `general.architecture` and metadata, with per-architecture
   graphs.
5. Spec first, tests from specs, then implementation ([process.md](../process.md)).

**Alternatives:** drive the upstream engine binary from our server (rejected, item 3).

**Invalidated if** a target architecture cannot be specified without reading undocumented kernels (then use black-box
differential testing against the oracle).
