# 0006: MCP client hub and the web app's chat features are out of scope

Status: accepted; **amended** (S12g is built) and (the web page is built; see ADR 0017 and S21). Amendments below.

**Decision.** S12g (the MCP client hub, `serve/mcp.py`: stdio and Streamable-HTTP MCP servers whose tools are offered to the model when a request sets `strata_mcp: true`) is **not implemented**. Related web-app-only request fields (`strata_mcp`, the monitor page, `/api/requests`, own-page-only control endpoints for the web UI) are not either. `strata_mcp: true` is not read. Structured `response_format` + MCP exclusivity is moot. *(Superseded for S12g: see the amendment below; the web-app half of this decision stands.)*

**Why.** Upstream's MCP hub exists to serve its own browser chat page: the page asks the server to run tools "with the user's rights on this PC" and loops model/tool rounds server-side (`run_with_mcp`, `max_rounds`). ADR 0003 dropped the desktop app and web page; every API client we target (OpenCode, Claude Code, Codex, chat apps) runs its own tools and sends tool results back through the ordinary tool-call protocol, which S12d implements. Implementing the hub would add a process-spawning, credential-handling subsystem whose only consumer does not exist here (security cost, no user).

**Alternatives.** Port the hub anyway (rejected: ~700 lines upstream plus a trust model nobody uses); make `strata_mcp: true` an error (rejected: unknown extension fields are ignored everywhere else, matching the Python server).

**Invalidated if** the web page or an equivalent first-party client returns, or users ask for server-side tool execution. Then write S12g from `serve/mcp.py` and `test_mcp.py` (25 tests) and keep the own-page rule of S12-R012.

**Effect on the numbers.** S12g has no requirements in the spec files, so coverage is unaffected; `GET /mcp` stays unimplemented. *(Superseded: `GET /mcp` is implemented — spec S12g-R019 — and S12g keeps its requirements in its own spec file.)*

**Amendment.** The maintainer's delegate decided to build S12g after all, as the spec's Decisions section records (Q1). Both stages are implemented and tested in `strata-server` (`ai-docs/specs/S12g-mcp-client.md`; tests `tests/mcp_hub.rs`, `tests/mcp_loop.rs`, upstream tests 1–25). Live: the `"strata_mcp": true` opt-in on `POST /v1/chat/completions` (JSON boolean only, only with at least one enabled server, only from the server's own page — or a `trusted_origins` entry — and never with a structured `response_format` or a forced `tool_choice`), the `strata_mcp` stream/response events, and `GET /mcp`. Deferred, as before: the web page, its Monitor card and the web-only presentation of those events. The hub runs tools with the user's rights on the machine (no sandbox); configure only servers you trust.

**Amendment.** The web page was built too, as S21 under ADR 0017: the upstream files are embedded unchanged and served (`/`, `/web/*`, `/fonts/*`, `/api-monitor` when `server.api_monitor` is on), with `/settings` for its shared sampling defaults. The `strata_mcp` events and the Monitor card are the page's own JavaScript over the endpoints the server already had; the Monitor card's request capture and the other open pieces are listed in S21's "What is not covered".
