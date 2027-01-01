# rusty-strata

Pure-Rust reimplementation of https://github.com/Niko1221/Strata (MIT), a local LLM engine + server + CLI + app.
Solo personal/research repo. Global defaults in `~/.claude/CLAUDE.md` apply (ai-docs convention, Rust CI, small commits).

- **State:** a CPU reference engine, a Vulkan backend (the only GPU path, ADR 0061), server, CLI, MCP client and server,
  web app. 10 crates plus `xtask`. Read `ai-docs/README.md` first; resume from `.claude/session-state.md` (branch,
  install state, open items).
- **Devices:** `--device cpu|auto|vulkan` (default `cpu`, Cargo feature `vulkan`). Per-architecture coverage, evidence
  and limits: `ai-docs/research/vulkan-engines.md`. Kernels are GLSL (still most of them) and rust-gpu.
- **Code rules:** read tensors through `GgufSet::view` and keys through `strata-engine/src/keys.rs`. Rules that several
  callers need live in device-free modules (`strata-vulkan/src/plan.rs`, `strata-engine/src/{indexer,ngram,le_bytes}.rs`
  and others listed in `ai-docs/architecture.md`); extend those instead of adding inline conditions. All architectures,
  engines and the activation-analysis tools stay, also those without a model file here (user decision).
- **Model files:** `/var/lib/strata/Strata-data/models/`. Some are larger than the 16 GB card or have no real-file run.
- Real-file device runs use a 13.5 GB VRAM cap for model and KV (label figures with it); `nemochonk` uses the
  governor's reserve instead.
- Upstream reference checkout (read-only, older source-install revision): `/var/lib/strata/strata`. Do not edit it.
  `strata.service` on testbox runs **this repo's** installed binary (`/usr/local/bin/strata`, a Vulkan release; see `.claude/session-state.md`) serving Qwen4-35B-A3B UD-Q5_K_XL (config `/etc/strata/strata.toml`, copy and
  rationale in local-setup `arch-node1/systemd/strata.toml` and local-setup ADR 0009; VRAM reserve 500 MiB configured, 1,024 applied by the floor rule of ADR 0067). Do not
  stop/restart it for experiments: free the card with `scripts/unload.sh` (it reloads on the next request).
  local-setup's stock `vram_watchdog.sh` kills every process named `strata`, the service included: use a copy that kills
  only the harness's port.
- Honesty rule: mark every stub/untested/unmeasured claim as such in the docs.
- Upstream is MIT: keep attribution and the LICENSE notice when porting code or kernels.

## Working rules (set by the user)

1. **Docs before everything else.** Read `ai-docs/README.md` and the relevant ADR/spec before touching code; for new work, write or update the spec/ADR first.
2. **Tests before code.** Write the failing test (or oracle/parity check) first, then the implementation.
3. **Review before commit.** Review every diff before committing, in this order: (a) correctness, (b) performance, (c) memory usage.
4. **Docs after implementation.** Once the code is done, update the docs (ADR, spec, `architecture.md`, README index, session state) to match what was actually built and measured; mark anything unmeasured or untested.
5. **Haiku sub-agents** where feasible and where they save tokens (search, read-through, mechanical edits, log digging). Review their output; don't accept their claims unverified. This covers Claude sub-agents only; opencode/local-model delegation still needs the user's explicit permission per the global rules.
6. **Scoped tests while implementing.** Run only the tests that cover the code path you are changing (`cargo test -p <crate> <filter>`; GPU tests serial per the VRAM rules). Run full `scripts/ci.sh` before a commit or when a feature is done, as appropriate.
