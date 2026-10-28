# S13: Configuration, run-config, model lifecycle

Status: **drafted**. Crate target: `strata-config` (+ lifecycle in `strata-server`).

## Purpose
One typed configuration for server+engine (replacing upstream's JSON "run config" that carries raw engine CLI args), with validation, safe editing, and the lazy-load/idle-unload lifecycle.

## Sources studied
`serve/runconfig.py` (all), example config `strata-swift-iq2_xs.json`, `serve/server.py` main()/config consumption (grep of `cfg.get`, L5331-L5600), `docs/VRAM_ELASTIC.md`.

## Upstream config (informational)
`strata-<model>.json`: `exe`, `args[]` (engine CLI), `cwd`, `tokenizer`, `model_name`, `log`, `lib_dirs`, `port`, `backend` (`hip|cuda`), `env{}`, `lazy_load`, `idle_unload_s`, plus optional: `host`, `api_key`, `cors_origins`, `trusted_origins`, `allowed_hosts`, `aliases`, `sampling{temperature,top_p,top_k,min_p,presence_penalty,frequency_penalty,seed...}`, `reasoning_budget_tokens`, `fit_max_tokens`, `anthropic_thinking`, `effort_position`, `engine_silence_s`, `api_monitor`, `open_browser`, `vision{}`, `mcp_servers`, `before_load`, `slot_save_path`, `parallel`, `layer_split`, `vram_elastic`, `vram_segment_mib`, `expert_profile_save[_every]`, `min_free_vram_mib`, `tool_call_recovery`, `reasoning_loop_recovery`, `repeat_stop_tokens`, `reasoning_close_retry`, `codex_*`, `hip_ordinal`. The Settings page may edit only these 15 keys (`EDITABLE`): `sampling.{temperature,top_p,top_k,min_p}`, `reasoning_budget_tokens`, `fit_max_tokens`, `anthropic_thinking(model|on_request)`, `effort_position(start|end)`, `aliases`, `idle_unload_s`, `lazy_load`, `engine_silence_s`, `api_monitor`, `open_browser`, `vram_reserve_mib`(engine arg `--vram-reserve-mib`, default 700).

## Requirements
- **S13-R001 Typed config** (`serde`, `deny_unknown_fields` for our own format; unknown-key *warning* mode for imported upstream configs). Sections: `model{path|pack, name, aliases, context, kv}`, `engine{backend, threads, vram_reserve_mib, expert_cache, prefill, spec{mode,max_draft,min_p}, mtp{path}, parallel}`, `server{host, port, api_key, cors_origins, trusted_origins, allowed_hosts, slot_save_path, api_monitor}`, `sampling{...}`, `reasoning{...}`, `lifecycle{lazy_load, idle_unload_s, engine_silence_s, min_free_vram_mib, before_load}`, `mcp{...}`. Format: TOML (human-edited) with JSON accepted; **no raw engine CLI args** (typed fields only; an `engine.extra` escape hatch is not provided).
- **S13-R002 Import:** `strata config import strata-xxx.json` converts upstream configs (map `args` we understand, warn on the rest); not required for runtime.
- **S13-R003 Validation:** every field range-checked with a precise message naming the key (as `runconfig.check`: e.g. `top_k: expected a whole number, at least 1 and at most 64, not 0`); cross-field checks (lazy_load vs vision; parallel vs engine capability; context <= model context_length); invalid config => startup error, not a partial start.
- **S13-R004 Safe editing** (`GET/POST /config`): only the whitelisted editable keys; request is atomic (all values validated before any change; one bad value => no change, 400); `null` removes a key (default applies); file written via tmp+fsync+rename and the previous file kept as `<name>.bak`; comments/unknown keys preserved (use `toml_edit`); changes apply from next model load (response says so). Response shape of `GET /config`: `{file, keys[{key,value,help,kind(number|bool|enum|names),choices?}], note}`.
- **S13-R005 Lifecycle:** states `Unloaded → Loading → Idle → Reading → Generating`, plus `Failed(reason)`. `lazy_load`: start unloaded, first request loads (503 `EngineStarting` while loading if the client does not wait? upstream: request waits; `/v1/models` lists `status.value = unloaded`). `idle_unload_s`: unload after this long without requests (never while a request runs or is queued); `POST /unload` => `{status:"unloaded"}` or 409 if busy; `POST /load`; engine death between requests => next request restarts it; death mid-stream => in-stream error then restart on next request; `engine_silence_s` (default 300 s, 0 = wait forever): end a request if the engine emits nothing for that long.
- **S13-R006 `before_load` hook**: optional external command run before loading (e.g. to free VRAM); runs with the user's rights; **not enabled via the web `/config`**; output logged; non-zero exit blocks the load with a clear error.
- **S13-R007 Environment overrides**: a documented set `STRATA_*` for the options we implement; any env var read must be listed in one registry (`strata-config/src/env.rs`) with its default and a doc string — no ad-hoc `getenv` (upstream has hundreds of undocumented `STRATA_*` switches; arch_defaults.cpp sets 18 for gfx1151 only).
- **S13-R008 Secrets:** `api_key` may be given as env name; never printed in logs; config files holding keys are created 0600 and loading refuses (warns) if group/world readable.
- **S13-R009 Reasoning/sampling defaults** precedence: request field > config `sampling` > model GGUF `general.sampling.*` > hard default (greedy). `reasoning_budget_tokens` default none.

## Test plan
Port `serve/test_runconfig.py` (9) and `test_lifecycle.py` (9), `test_restart_waiters.py` (11), `test_fatal_recovery.py` (8), `test_quiet_cancel.py` (5) with a controllable fake engine (can die, stall, refuse) — behavior-level tests; config validation table tests; atomic-write crash test (kill between tmp write and rename leaves old file intact); precedence tests.

## Open questions
O1 Do users rely on upstream's raw `args` passthrough? (We drop it.) O2 Which `STRATA_*` env switches to honour (inventory later, from `grep -o 'STRATA_[A-Z0-9_]*'` over upstream: not done).
