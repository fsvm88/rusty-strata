# Session state (resume log)

Short crash-resume journal. Durable content lives in `ai-docs/` (read `ai-docs/README.md` first; "Current state" there is canonical). The long per-session journal that used to be here is in git history: `git show 54406a6:.claude/session-state.md`. Every entry in it names the spec/ADR sections that carry its evidence.

## Where we are (late)
- `main` at `fe62db4`; `scripts/ci.sh` exit 0 on it (1306 + 572 tests).
- Done today (details in the ADRs named): attention value columns transposed once per kv head (ADR 0019 11th); route totals decay 7/8 per due HIP pass (ADR 0021 addendum); device kernel trace (12th); layer input quantised once, dead Q8_0 quantisations skipped (13th); one launch per matrix for a token's routed experts, Qwen3 only (15th, device 13.3 -> 8.5 ms/token at 256 tokens); the HIP-vs-CPU parity failures bisected (14th) and FIXED (16th): device `cosf`/`sinf` differed from the host libm, rope now reads a host-made (cos, sin) table, HIP logits equal the CPU engine bit for bit on Qwen3-30B, Mixtral, Qwen1.5-MoE (real-file tests now assert exact equality).
- CPU decode (ADR 0022): total 107 -> 60 ms/token at 32 threads, bit-identical, fingerprints unchanged; `--threads 8` another ~20% on this machine (default left as S13-R010 says; user decision whether to change it or the `strata tune` sweep).
- ci.sh green on `b8f6193`. Qwen3.6 IQ2_M real file (strata-eval/baseline) and `expert_place_real` re-run: bit-identical to CPU (ADR 0019 18th). Distill Q6_K there is truncated.
- Shared-expert gate now on device in model35/model4 (ADR 0019 18th), untimed.
- VRAM exhaustion (desktop restart) was a sweep run without `--exact` (3 real tests in parallel); always `--exact` and one test at a time.
- Open: `qwen4exp` HIP not re-run after the rope change (no pack fits); its real-file floor is unverified. The grouped expert launches (ADR 0019 17th) are in all four chunk paths; only Qwen3 has a timing; Qwen3.6/qwen4exp are synthetic-only. Decay factor 7/8 swept (ADR 0021 addendum: best of five on one file, HIP only). Cross-layer slot rebalancing not designed. Stage 5 on the `qwen4exp` pack cannot run here.
- Decisions that need the user: WGSL vs ADR 0002; `connect --write/--check` formats (omp/pi/Hermes/OpenClaw); deepseek2/3 and gpt-oss; S18 vision; CPU phase split (ADR 0020 policy).
- Test VRAM cap: 12 GB. Real-file runs one at a time, use `--exact`. `strata.service` is never stopped for experiments. A shared target dir with a temporary worktree leaves stale paths in test binaries (two false CI failures): give worktrees their own CARGO_TARGET_DIR. `.claude/worktrees/` holds 28 old merged agent worktrees, not removed.
