# Qwen4 parity harness (ADR 0051)

Scripts behind the like-for-like and A/B figures against the reference engine, copied from a session scratchpad.
**Historical: they target the retired HIP backend and are not portable** (hard-coded scratch paths, `card1`, a
reference binary under `/var/tmp`, `--features hip` builds).

`lflP.sh` (alternates the reference's `bench` and our server), `realreq.py` with `realprompt.txt` (three streamed
8,377-token requests; TTFT, decode rate, reply hash), `ab.sh`/`abcfg.sh` (frozen-profile A/B), `cfgP.toml`/`cfgP7.toml`
(expert cache 6,144 / 7,168 MiB; their `vram_budget_mib = 3072` caps all device bytes on Vulkan and is refused,
S19-R053), `gates.sh` with `wd_safe.sh` (quality gates under a watchdog that spares `strata.service`),
`dprofP.sh`/`dana.py` (HIP kernel traces), `profile/` (learned expert profiles).

Rules that carry over: compare only same-text reply pairs, alternate arms, discard watchdog-killed runs
(see `../lessons.md`).
