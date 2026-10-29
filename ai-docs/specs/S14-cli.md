# S14: `strata` command-line tool

Status: **`models list` implemented (R010: `strata models list [--dir D] [--install-dir D] [--output json]`, detects split sets, missing shards and truncated files; tested incl. real packs); `launch` implemented: `--plan`, start (detached `strata serve`, waits for /health), `--status`, `--stop`, `--show-key`, `--restart`, access/keys, run-state files keyed by port with start-time validation + lock (R002-R004, R006, R011 exit codes, R012; verified end-to-end on Qwen3.6). Presets (R007: `--preset/--save-preset/--list-presets/--delete-preset`, JSON, case-insensitive unique names, verified live). `strata doctor` (CPU/RAM/graphics/model fit/port; honest that the engine is CPU-only; R013 CPU fallback). `strata connect [APP]` print/`--write` implemented (R009; apps opencode, claude-code, codex, chat; templates from upstream DETAILS.md, not from upstream code, which this checkout lacks; key masked unless `--show-key`; `--write` asks, keeps `.bak`; **`--check` and the other upstream apps omp/pi/Hermes/OpenClaw not done**). Not yet: `--set` (R008), `connect --check`, `models import --plan`, kv/parallel/mtp flags, `doctor`.** Originally: drafted (scope + flag-level contract from docs; behavior of `cli.py` itself not yet read)**. Crate target: `strata-cli` (clap) + `strata-serve` binary mode.

## Purpose
`strata launch|connect|models|...` with the same flags and machine-readable output as upstream for the in-scope subset, but built around **one self-contained Rust binary** (CLI + server + engine in-process): there is no separate engine package to download, sign-check or test-start, no Python, no `setup.py`.

## Sources studied
`docs/TERMINAL_LAUNCH.md` (read in full, from GitHub 46c152a), `AGENTS.md` flag summary, directory listings of `strata_cli/` (cli.py 130 KB, monitor/dashboard/render ~170 KB, bench ~225 KB, tune ~25 KB, update_cmd 16 KB, connections 13 KB, client 29 KB) and `strata_control/` (runtime.py 75 KB, updater.py 81 KB, engine_component.py 55 KB, autotune 54 KB, tuning 41 KB, calibration 39 KB, models 47 KB, management 36 KB, presets 25 KB, discovery 19 KB, gpu_fit 15 KB, dsv41_* ~70 KB, ...). **None of the Python was read**; `[UNVERIFIED]` everything about internals (state file locations, exact human output, exit codes beyond those documented).

## Scope decision (autonomous, ADR-worthy: record as ADR 0004 in Stage A end)
| Area | Decision |
| --- | --- |
| `launch` core: `--plan`, start (`--no-tui`/`--yes`), `--status`, `--stop`, `--show-key`, `--restart`, presets (`--preset/--save-preset/--list-presets/--delete-preset`), `--model-path`, `--data-dir`, `--context`, `--kv`, `--parallel`, `--mtp`, `--gpu`, `--set`, `--access local|lan`, `--port`, `--api-key[-env]`, `--new-key`, `--no-api-key`, `--output human|json` | **in scope (M1)** |
| `connect <app>` print / `--write` / `--check` (+ `--url --key --key-env --model --context --preset --yes --show-key --output json`) for OpenCode, Codex CLI, Claude Code, omp, pi, Hermes, OpenClaw | **in scope (M1)**: pure text generation + two HTTP probes; needs per-app config templates (S14b, from upstream `connections.py` 13 KB) |
| `models list`, `models import PATH --plan` (discovery of GGUF packs on disk) | in scope (M1), simplified |
| `monitor` TUI (7 views) | in scope later (M3), ratatui; reads `/metrics` |
| `--access cloudflare|tailscale` | deferred (external binaries); `--vision`, `--drafting dflash2`, `--tune`, `strata bench`, `autotune/calibration/tuning`, `strata update` + signed feed, `dsv41_*`, Mac/Windows/Intel/SYCL specifics, `--pool-cores`, `--gpu-roles` | **deferred / dropped** (see reasons: engine differs; tuning relates to upstream's CUDA/HIP kernel knobs; update feed is upstream's) |
| Interactive launch screens (10 steps) | deferred (M3+); `--no-tui` and flags are the contract |
Rust-specific replacements: `strata doctor` (hardware/driver/model-fit report) replaces most of `strata_control/{doctor,readiness,gpu_fit,vram_fit}`; model download = `strata models pull` (HTTP range resume + sha256) replacing `setup.py` control mode (S16).

## Requirements (flag-level contract; semantics from docs)
- **S14-R001 `launch --plan`**: prints model, context, kv, parallel, access/port, what would be downloaded (0 when everything present), where the model goes (VRAM/RAM split); **changes nothing**; exit 0. `--output json` gives the same as one object.
- **S14-R002 start**: `--yes` = no questions, never restarts a running model; `--no-tui` = no screens: serve, print address(es), return with the server **left running** (daemonised child or user service; exit 0 once `/health` answers and the model is loaded or lazily loadable); unknown flag/model => plain message with the closest match, exit non-zero.
- **S14-R003 already running**: same choices => no restart, print running addresses, exit 0. Different choices with `--no-tui`/`--yes` => refuse with one line naming running model, port, settings, non-zero exit; `--restart` stops it first. Different `--port` => second server alongside (with a VRAM warning).
- **S14-R004 `--stop`**: stops the running launch (selectable with `--preset`), unloads the model, frees VRAM; idempotent. **`--status`**: model, port, access, key presence, loaded state, context, parallel, uptime; `--output json`. **`--show-key`**: prints the API key of the running launch.
- **S14-R005 context** `32k|64k|128k|256k` or integer tokens; `kv` in `int8|q4_0|k8v4|fp16` (engine support per S07); `parallel` 1..8 (default "fit to card": 12 GB:1, 20:2, 24:3, >=32:4; upstream default; ours bounded by S09/S10 capability, initially 1); `--mtp on|off`.
- **S14-R006 access/keys**: `local` binds 127.0.0.1; `lan` binds all interfaces **and generates an API key** unless `--no-api-key` (warning: anyone reaching the port can use the model and tools); `--api-key KEY | --api-key-env NAME | --new-key | --no-api-key`; key printed only by `--show-key`/`connect --show-key`, masked elsewhere; stored with 0600 permissions.
- **S14-R007 presets**: small files in a `launch-presets/` directory (one per preset, name unique, case-preserving), fields: name, model, family, context, kv, parallel, mtp, access, port, set-overrides, last_used; `--preset NAME` applies, other flags override for this start only, `--save-preset` persists. Format: ours (TOML or JSON) — **not** required to be file-compatible with upstream (decide: JSON for simplicity); import of upstream presets is optional.
- **S14-R008 `--set KEY=VALUE`**: advanced engine settings (our own registry) and `STRATA_*` env-compatible names where they map to something we implement; unknown names => warning, not refusal.
- **S14-R009 `connect`**: `strata connect` lists apps; `connect APP` prints config file(s) + environment with address/key/model/context filled in (key masked unless `--show-key`); `--write` writes after asking (unless `--yes`), **backing up anything replaced**; `--check` sends one prompt and one tool call "the way that app does" (wire shape per app: e.g. Claude Code => Anthropic Messages with `?beta=true`; Codex => Responses API; OpenCode/omp/pi/Hermes/OpenClaw => chat completions) and reports `checks[{name,ok,detail,seconds}]`, `checked_server`, `ok`; exit 0 iff both checks pass, else 1 with `error`. Known per-app limits printed in plain words (Claude Code needs `CLAUDE_CODE_MAX_CONTEXT_TOKENS`; OpenCode needs `limit.input`; Hermes refuses windows < 64K unless set up as the config does; OpenClaw needs Node >= 24.16).
- **S14-R010 `models list`**: search the install dir (`--install-dir`/`STRATA_INSTALL_DIR` exclusively when given), our own data dir, remembered dirs; list GGUF packs with architecture, quant mix, size, shards complete?; `models import PATH --plan` reports what exists (config, draft layer) and copies/moves nothing.
- **S14-R011 errors/exit codes**: 0 success; 1 operation failed; 2 usage error; messages are plain sentences with the next step; `--output json` errors are `{ "ok": false, "error": "..." }`.
- **S14-R012 run state**: a single state file (pid, port, access, model, config hash, start time) under the user runtime dir, written atomically, validated against the live process on read (stale => cleaned); two concurrent `launch` invocations are serialised with a lock.
- **S14-R013 no-engine case does not exist** (self-contained binary). Hardware support gaps (no supported GPU) => CPU-only fallback with a warning, never a hard refusal.

## Rust improvements
Single static-ish binary; typed config with validation and migration; atomic file writes (tmp+rename+fsync) everywhere; no shell-outs for process control (use pidfd/`std::process`); clear structured error types with `--output json`; `doctor`.

## Test plan
Golden-output tests for `--plan`/`--status` with fake hardware; flag parsing table tests (every row of the flag table above, including closest-match suggestions); state-file/lock concurrency tests; `connect` templates golden files per app (from upstream `connections.py` outputs captured for fixed url/key/model/context); `connect --check` against the mock-engine server (S12) for each wire shape; presets round-trip; `--stop` idempotence.

## Open questions
- **O1** Read `cli.py` + `connections.py` + `presets.py` + `runtime.py` for exact outputs, env var names, state file layout (S14b).
- **O2** Do we daemonise ourselves or require systemd/launchd? (Recommendation: self-daemonise via fork-exec of `strata serve` with a pidfile; provide a sample systemd unit.)
- **O3** Interactive screens: not before M3.


Note: upstream's `strata_cli/connections.py` turned out to be *monitor connection records*, not the per-app `connect` templates; those templates live elsewhere upstream and remain unread (O1).
