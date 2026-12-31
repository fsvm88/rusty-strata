# 0017: Embedded web app assets

Status: accepted. Spec: S21.

**Context:** [0002](0002-purity-definition.md) keeps our code Rust. Upstream's server serves a browser chat page and an
API monitor page (HTML, CSS, JavaScript, an SVG sprite, the Outfit font).

**Decision:** embed the unmodified upstream files from `crates/strata-server/web/` with `include_bytes!` and serve them
from Rust routes (`webapp.rs`). They are third-party assets with attribution (`web/NOTICE.md`; MIT, the font under SIL
OFL), so 0002 holds. An edit would make them our code and needs a new decision.

**Alternatives:** write our own page in Rust/WASM (months of work, no parity); serve from disk (install step, missing
files); serve nothing (the server already implements the endpoints the page calls).

**Invalidated if** the page needs edits, the maintainer rules out shipping third-party JavaScript, or upstream relicenses
incompatibly.
