# rusty-strata

Pure-Rust reimplementation of https://github.com/Niko1221/Strata (MIT), a local LLM engine + server + CLI + app.
Solo personal/research repo. Global defaults in `~/.claude/CLAUDE.md` apply (ai-docs convention, Rust CI, small commits).

- **State: planning only. No code exists yet.** Read `ai-docs/README.md` first; resume from `.claude/session-state.md`.
- Upstream reference checkout (read-only, older source-install revision): `/var/lib/strata/strata`. Do not edit it.
  Upstream runs as `strata.service` on testbox; do not stop/restart it for experiments.
- Honesty rule: mark every stub/untested/unmeasured claim as such in the docs.
- Upstream is MIT: keep attribution and the LICENSE notice when porting code or kernels.
