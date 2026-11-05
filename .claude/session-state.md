# Session state (resume log)

Short crash-resume journal. Durable content lives in `ai-docs/` (read `ai-docs/README.md` first; "Current state" there is canonical). The long per-session journal that used to be here is in git history: `git show 54406a6:.claude/session-state.md`. Every entry in it names the spec/ADR sections that carry its evidence.

## Where we are
- `main` was at `54406a6` before the cleanup; tree clean once the docs-cleanup commit is in (the commit after `54406a6`). Last full `scripts/ci.sh` exit 0 at `75cb231` (130 s); later commits are docs only.
- Newest work: ADR 0021 stages 1-4, HIP per-expert placement and the adaptive swap pass at request starts (synthetic evidence; one real-file placement comparison, Qwen3-30B Q4_K_M, 12 GB cap: learned profile 48.3 vs 51.2 ms/token per-tensor).
- Test VRAM cap: 12 GB (memory file `vram-cap`). Real-file runs one at a time, release builds. `strata.service` on testbox is never stopped or restarted for experiments.
- CI notes: `scripts/ci.sh` uses nextest (device group capped at 8 threads); the unsafe allowlist and no-eprintln tests bite on new HIP code.
- Housekeeping: `.claude/worktrees/` holds 28 agent worktrees, all branches merged into main (`git branch --no-merged main` is empty); several are locked. Not removed; clean with `git worktree remove` (+ `-f -f` for locked) when you want.

## Next candidates
1. ADR 0021 stage 5: in-place `/v1/vram` resize on HIP (not built).
2. Real-file adaptive cold-start run on HIP: does the adaptive pass reach the learned-profile numbers? (no real-file run of the adaptive pass exists).
3. CPU-tail attention profiling at long context (cost not separated from the HIP layers).
4. HIP/device perf items: bucketed tile kernel slow per call, Mixtral/Qwen2 bucketed path, QSA rank O(blocks^2), `qwen4exp` per-token syncs (router ids and delta-net gates).
5. Decisions that need the user: WGSL vs ADR 0002; `connect --write/--check` formats (omp/pi/Hermes/OpenClaw, absent upstream); deepseek2/3 and gpt-oss (new numerics, no oracle); S18 vision (skipped, no projector file); CPU phase split (ADR 0020 policy).
6. Unmeasured, listed in the README "Current state": `serve --device hip --kv-resident` on the large file, MTP on more than 3 prompts, a real Grafana for the shipped dashboard, a real-driver device-loss injection.
