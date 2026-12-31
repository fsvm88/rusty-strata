# 0006: MCP client hub and web app (first excluded, then built)

Status: **superseded.** Both are built: the MCP client hub (spec [S12g](../specs/S12g-mcp-client.md), `strata-server`)
and the web pages ([0017](0017-embedded-web-app-assets.md), spec S21).

**Context:** upstream's MCP hub serves its own browser page, which asks the server to run tools with the user's rights
and loops model and tool rounds on the server.

**Original decision:** build neither, since API clients run their own tools and a hub adds a process-spawning,
credential-handling subsystem with no user. The maintainer then asked for both.

**Current behaviour:** `"strata_mcp": true` on `POST /v1/chat/completions` (a JSON boolean, only with at least one
enabled server, only from the server's own page or a `trusted_origins` entry, never with structured `response_format` or
a forced `tool_choice`), `strata_mcp` events, and `GET /mcp`.

**Consequence:** the hub runs tools with the user's rights on the machine, without a sandbox. Configure only trusted
servers.
