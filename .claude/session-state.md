# Session state (resume log)

Short crash-resume journal. Durable content lives in `ai-docs/` (read `ai-docs/README.md` first; "Current state" there is canonical). The long per-session journal that used to be here is in git history: `git show 54406a6:.claude/session-state.md`. Every entry in it names the spec/ADR sections that carry its evidence.

## Where we are
- `main`: `230f4c8` (attention value columns transposed once per kv head, bit-identical on 3 real files, ~6% faster, noisy; ADR 0019 eleventh pass), `921bfc4` (route totals decay 7/8 per due pass; long-history topic change now recovers: first topic-B request 44.8%/46.6 ms -> 75.9%/34.6 ms; ADR 0021 addendum), then the ADR 0019 twelfth pass (rocprofv3 kernel trace: device is 13 of 98 ms/token, so device-kernel work has a small ceiling).
- Not re-run after `921bfc4`: the full `scripts/ci.sh` (only the strata-server hip suites, 409 passed after fixing one cumulative-count assertion).
- Not done / open: stage 5 on the `qwen4exp` pack (homes do not fit RAM, cannot be run here); the device-trace candidates 1-5 (ADR 0019 twelfth pass) and the other HIP perf items are unscheduled because the CPU tail dominates; cross-layer slot rebalancing is not designed; decay factor 7/8 is untuned (no sweep); decay is HIP only (wgpu is cumulative).
- Decisions that need the user: WGSL vs ADR 0002; `connect --write/--check` formats (omp/pi/Hermes/OpenClaw); deepseek2/3 and gpt-oss; S18 vision; CPU phase split (ADR 0020 policy).
- Test VRAM cap: 12 GB. Real-file runs one at a time, use `--exact`. `strata.service` is never stopped for experiments. `.claude/worktrees/` holds 28 old merged agent worktrees, not removed.
