# Session state (resume log)

Short crash-resume journal. Durable content lives in `ai-docs/` (read `ai-docs/README.md` first; "Current state" there is canonical). The long per-session journal that used to be here is in git history: `git show 54406a6:.claude/session-state.md`. Every entry in it names the spec/ADR sections that carry its evidence.

## Where we are (evening)
- `main`: the three HIP next-step items are done; see ADR 0021 "Stage 4 real-file run" and "Stage 5 built" and ADR 0019 "ninth pass". The last stage 5 commit is the one after `4f356ff`. Last full `scripts/ci.sh` exit 0 was at `75cb231`; since then the HIP/server suites listed in the stage 5 commit were run by hand, `scripts/ci.sh` was NOT re-run.
- Done today: (1) the adaptive tier's cold start ranks expert by expert (the layer-major start could not adapt): real file 46.8-48.1 ms/token against 51 per tensor; (2) stage 5, in-place `/v1/vram` on HIP, plus the fix that HIP's free memory is `min(hipMemGetInfo, sysfs mem_info_vram_used)` (hipMemGetInfo ignores other programs' 2.7 GB); (3) CPU-tail profile: attention on one thread drives the growth (433 of 471 ms/token at 2048 tokens).
- Test VRAM cap: 12 GB (memory file `vram-cap`). Real-file runs one at a time, release builds. `strata.service` on testbox is never stopped or restarted for experiments.
- CI notes: `scripts/ci.sh` uses nextest (device group capped at 8 threads); the unsafe allowlist and no-eprintln tests bite on new HIP code.
- Housekeeping: `.claude/worktrees/` holds 28 old agent worktrees, all merged; several locked. Not removed.

## Next candidates
1. Run `scripts/ci.sh` once (not run since `75cb231`).
2. Parallelise `strata_engine::attention::attend_core` across heads on the rayon pool (bit-identical by construction; check with the S17 snapshot harness and the llama.cpp oracle tests): the biggest measured cost on a layer split at long context.
3. Not measured: the duration of one adaptive swap pass; the quality of the adaptive tier after a topic change; stage 5 on a non-qwen3moe real file; a test that a shrink allocates nothing at any moment and that the sync precedes the free.
4. HIP/device perf items, unscheduled: bucketed tile kernel slow per call, Mixtral/Qwen2 bucketed path, QSA rank O(blocks^2), `qwen4exp` per-token syncs.
5. Cross-layer slot rebalancing (a swap stays inside its layer; the cold start now gives every layer equal slots, so a layer that needs more cannot get them): not designed.
6. Decisions that need the user: WGSL vs ADR 0002; `connect --write/--check` formats (omp/pi/Hermes/OpenClaw); deepseek2/3 and gpt-oss; S18 vision; CPU phase split (ADR 0020 policy).
