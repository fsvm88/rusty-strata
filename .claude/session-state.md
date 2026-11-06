# Session state (resume log)

Short crash-resume journal. Durable content lives in `ai-docs/` (read `ai-docs/README.md` first; "Current state" there is canonical). The long per-session journal that used to be here is in git history: `git show 54406a6:.claude/session-state.md`. Every entry in it names the spec/ADR sections that carry its evidence.

## Where we are (evening)
- `main`: the three HIP next-step items are done; see ADR 0021 "Stage 4 real-file run" and "Stage 5 built" and ADR 0019 "ninth pass". Commits `cd3b9ff`, `4f356ff`, `74f7db8`. `scripts/ci.sh` exit 0 (122 s) and the HIP stub check passed on the tree of `74f7db8`; the strata-hip and strata-server hip suites also ran serially (all green).
- Done today: (1) the adaptive tier's cold start ranks expert by expert (the layer-major start could not adapt): real file 46.8-48.1 ms/token against 51 per tensor; (2) stage 5, in-place `/v1/vram` on HIP, plus the fix that HIP's free memory is `min(hipMemGetInfo, sysfs mem_info_vram_used)` (hipMemGetInfo ignores other programs' 2.7 GB); (3) CPU-tail profile: attention on one thread drove the growth (433 of 471 ms/token at 2048 tokens); `attend_core` now runs the heads on the rayon pool (bit-identical): 240 ms/token at 2048.
- Test VRAM cap: 12 GB (memory file `vram-cap`). Real-file runs one at a time, release builds. `strata.service` on testbox is never stopped or restarted for experiments.
- CI notes: `scripts/ci.sh` uses nextest (device group capped at 8 threads); the unsafe allowlist and no-eprintln tests bite on new HIP code.
- Housekeeping: `.claude/worktrees/` holds 28 old agent worktrees, all merged; several locked. Not removed.

## Next candidates
1. Attention is still the growth driver on a CPU tail (0.073 ms per context token after the head-parallel `attend_core`, ADR 0019 tenth pass): `perf` it again (the strided value-column gather per head is the first suspect), or run more layers on the device.
2. Not measured: count decay (the adaptive counts are cumulative: a very long history would slow a later topic change); stage 5 on the `qwen4exp` Swift pack (its homes do not fit in RAM); a device-side profile of a pass. Verified: `/v1/vram` over real HTTP, stage 5 on four real files, sync-before-free order, pass cost, topic change, head-parallel attention bit-identical on all five architectures (ADR 0021, ADR 0019).
3. HIP/device perf items, unscheduled: bucketed tile kernel slow per call, Mixtral/Qwen2 bucketed path, QSA rank O(blocks^2), `qwen4exp` per-token syncs.
4. Cross-layer slot rebalancing (a swap stays inside its layer; the cold start now gives every layer equal slots, so a layer that needs more cannot get them): not designed.
5. Decisions that need the user: WGSL vs ADR 0002; `connect --write/--check` formats (omp/pi/Hermes/OpenClaw); deepseek2/3 and gpt-oss; S18 vision; CPU phase split (ADR 0020 policy).
