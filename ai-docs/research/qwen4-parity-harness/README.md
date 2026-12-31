# Qwen4 parity harness (ADR 0051), as run

These are the scripts behind the like-for-like and A/B numbers in `ai-docs/research/qwen4-35b-a3b.md` and ADR 0051's
Status, copied verbatim from the session scratchpad. **They are not portable as they stand.** They hard-code that
scratchpad (`$SCRATCH`), the card's sysfs node (`card1`), the model path under
`/var/lib/strata/Strata-data/models/qwen4-35b-a3b/`, and the reference binary at `/var/tmp/rustingstrata-target/release/rustingstrata`.
To rerun them, copy them into a scratch directory and change those paths. Binaries (`strata_kNN`) are copies of
`target/release/strata` built with `--features hip` at the commit under test.

| File | What it does |
|---|---|
| `lflP.sh` | **The like-for-like.** Runs the reference's `bench` (`--gpu --backend hip --pp 8192 --tg 200 --reps 3 --kv q8 --vram-margin 2800 --mtp 0 --ctx 16384 --prompt-file realprompt.txt`) and our server (`$OURS serve --config $OCFG`, then `realreq.py`), alternating `ref, ours, ref, ours`, with an optional seed run of ours first (`SEED=1`). Usage: `OCFG=cfgP.toml OURS=strata_kNN ./lflP.sh`. An arm starts only with 12,800 MiB of VRAM free and no game running. A run is VOID if free VRAM falls under 1,100 MiB. It kills only its own PIDs. |
| `realreq.py` | Sends three streamed chat requests (`temperature 0`, 200 tokens out) built from `realprompt.txt`, 8,377 prompt tokens each. A `[rep]` prefix stops the prefix cache from skipping the prefill. Prints TTFT, decode tok/s (chunks after the first over the time after the first), prefill estimate (prompt tokens over TTFT), and a hash of the reply text. |
| `realprompt.txt` | The first 23,600 characters of `ai-docs/research/memory-utilization-audit.md`, as it stood then. |
| `cfgP.toml` | Our server config: int8 KV, context 16,384, dense budget 3,072 MiB, expert cache 6,144 MiB, `expert_adapt_every = 32`, a learned profile persisted with `expert_profile_save` (rewritten every 2 requests). The reference persists its profile by default, so this is the like-for-like condition. |
| `cfgP7.toml` | `cfgP.toml` with the expert cache at 7,168 MiB (added evening). Lowest free VRAM ~2,990 MiB in the like-for-like, against the reference's 2,746: still less of the card than the reference uses. ADR 0051 reports both caches. |
| `ab.sh` | Frozen-profile A/B arms (evening; scratchpad paths of that session): `ARMS="label:binary:config:ENV=..,.." ./ab.sh`, each arm one server and three `realreq.py` requests, the frozen profile restored before every arm, the same room/VOID rules as `lflP.sh`. |
| `abcfg.sh` | A/B between our builds. Before every arm it restores a frozen copy of the learned profile (`frozen.bin`, not kept: copy any `q5xl-learned.bin` pair). The arms are on its last line, as `CFGF=cfgP.toml arm <label> <binary> [ENV=..]`. |
| `dprofP.sh`, `dana.py` | A `rocprofv3` kernel trace of an 8k bench (two reps, 200 tokens), and its per-token decode breakdown: kernels by total time, launches a token, median inter-launch gap. |
| `gates.sh`, `wd_safe.sh` | The quality gates (`rs_bench.py` phases `qc,fresh,fresh2` in the local-setup repo's `freshbench/rusty-strata-eval`, cache 6,144 MiB) under a VRAM watchdog. The watchdog spares `strata.service` and kills only other `strata` PIDs. |

Profiles (`profile/`, the `expert_profile_save` file and its `.counts` file):
- `q5xl-learned.bin` is the state after the R140 like-for-like (written). That run started from the state the last A/B arm left: `frozen.bin` plus one arm's updates. The ADR 0051 numbers were measured on this lineage.
- `frozen.bin` is the copy `abcfg.sh` restores before every arm.
- To reproduce, point `cfgP.toml`'s `expert_profile_save` at a copy of the learned pair. A cold start (no file) begins from the synthesized ranking and reads slower: run `lflP.sh` with `SEED=1` and a few rounds before comparing.

Reading the numbers:
- **Reply bits depend on expert placement.** With the CPU pool on, CPU-order sums make the reply depend on which experts are host-resident. The learned profile changes between requests, so compare only same-text pairs. The first two requests of an arm usually give `94219ba94c87`; the third gives `69667ed50083` with a frozen profile.
- **The first request is slow because of pinned allocation.** When the page cache is full, its TTFT is 6.4-7.7 s against 4.7-5.0 s settled. Settled prefill is the second and third requests.
- **Host state drifts during the day.** Alternate the arms; never compare runs made hours apart.

**HIP era (2026-12-31):** `gates.sh`, `cfgP.toml` and `cfgP7.toml` set `vram_budget_mib = 3072`, which meant the dense
part on HIP. On Vulkan it caps all device bytes and the load is refused (S19-R053); remove or raise it to rerun them.
