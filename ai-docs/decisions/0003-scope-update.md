# 0003: Scope update (supersedes parts of 0001)

Status: accepted (user decisions).

1. **Desktop app dropped** (no Tauri/Node host). Terminal CLI (`strata launch/status/stop/connect/...`) is in scope.
2. **First parity target:** Swift 1.5 IQ2_XS (arch `qwen4exp`, already on testbox, 64 GB on disk).
3. **No runtime dependency on the upstream engine binary.** Supersedes the "server drives upstream engine" phase in 0001.
   Upstream stays available only as a *test oracle* (reference outputs), never linked or spawned by shipped code.
   Server testability comes from a scripted mock engine behind an engine trait (upstream does the same with `MockEngine`).
4. **Any MoE model is in scope** (not just Qwen/DeepSeek). Consequence: model code is data-driven by GGUF
   `general.architecture` + metadata, with per-architecture graph definitions; `qwen4exp` is first, others added later
   (candidates: qwen2moe/qwen3moe, mixtral, deepseek2/3, gpt-oss, olmoe...). Not yet scoped in detail.
5. **Process:** spec first -> tests derived from specs -> implementation. See ../process.md.

**Invalidated if:** the spec phase shows qwen4exp cannot be specified without reading proprietary/undocumented kernels
(then fall back to black-box differential testing against the oracle).
