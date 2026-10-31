# 0017: Embedded web app assets (upstream HTML/CSS/JS/SVG/fonts)

Status: accepted. Spec: S21.

## Context
ADR 0002 defines "pure Rust" as: all code **we write** is Rust; no non-Rust code of ours. Upstream's server serves a small browser chat page and an API monitor page (`serve/web/*`: HTML, CSS, JavaScript, an SVG sprite and the Outfit font). Those files were copied unchanged into `crates/strata-server/web/`, and the task is to serve them from `strata-server` (S21). The alternative of leaving the web app deferred was ADR 0006's scope.

## Decision
Embed the unmodified upstream assets in the `strata-server` binary with `include_bytes!` (no new dependency) and serve them from Rust routes. ADR 0002 is not broken by this: we write no non-Rust code; the embedded files are third-party assets used as-is, with attribution (`crates/strata-server/web/NOTICE.md`). An edit to any of them would make it our code and would have to be decided under ADR 0002 first.

## Alternatives
- **Write our own page in Rust/WASM:** allowed by ADR 0002, but months of work with no parity (the page's behaviour is specified only by its own JavaScript and CSS), and it would still leave the route/`/settings` contract in S21 to keep. Rejected for now.
- **Serve from disk** (a `--web-dir`, or files next to the binary): needs an install step, can break when a file is missing, and makes what is served depend on the machine's file tree; upstream's server reads from its own source tree, which a distributed binary does not have. Rejected; the cost of embedding is about 200 KB in the binary.
- **Serve nothing** (keep ADR 0006's deferral): the server already implements every endpoint the page calls and the files exist, so embedding is cheap; rejected as strictly less useful.

## What would invalidate it
- The page needing edits (a bug fix, an endpoint change, dropping a feature): then the files are no longer unmodified third-party assets, and either the edit is upstreamed, the page is rewritten as our code (ADR 0002), or this decision is retired.
- The maintainer ruling against shipping third-party JavaScript (or HTML/CSS) in the binary at all.
- Upstream relicensing in a way incompatible with this project (the files are MIT plus the font under the SIL OFL; `NOTICE.md` records both).
