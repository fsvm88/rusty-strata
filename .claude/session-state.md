# Session state (resume log)

Short crash-resume journal. Durable content lives in `ai-docs/` (read `ai-docs/README.md` first; "Current state" there is canonical). Earlier, longer versions of this file are in git history (`git show 54406a6:.claude/session-state.md` for; the version cleanup holds the per-day notes for .. With every number and ADR pointer).

## Where we are
- `main` at the cleanup commit on top of `2424fad`; `scripts/ci.sh` exit 0 (107 s).
- Done: gpt-oss, DeepSeek V2/V3/V3.2/V4/V4.1 on the CPU engine (ADR 0024, specs S17e..S17i) and on HIP (ADR 0025, spec S24; bit-identical to the CPU engine on synthetic and real files; chunked device prefill; gpt-oss decode grouped expert launches `2424fad`). V4/V4.1 device path is a matvec offload and is SLOWER than the CPU engine (documented). All numbers: S24 and `ai-docs/README.md`.
- Open: more kernel fusion for gpt-oss decode (small gains; a packed-nibble MXFP4 kernel was slower and dropped, S24). DSpark draft is parked (new subsystem + separate GGUF, needs a user decision). Vision (S18) out of scope (ADR 0023).
- Decisions that need the user: none open.
- Hardware note: the machine reset itself on an uncorrected CPU machine check (AMD data fabric sync flood, MC5 execution unit on CPU 2; an earlier UMC UECC). User chose to watch for recurrence. If it recurs, `sudo sqlite3 /var/lib/rasdaemon/ras-mc_event.db 'select * from mce_record'` and the "Previous system reset reason" line in `journalctl -k -b 0`. After a crash, `target/release/strata` and incremental artifacts may be corrupt: delete and rebuild.
- Test rules: VRAM cap 12 GB; real-file runs one at a time with `--exact`; `strata.service` is never stopped for experiments; give any temporary worktree its own `CARGO_TARGET_DIR`. Real models in `/data/rusty-strata-models` (~630 GB, user's, do not delete).
- Cleanup done: 27 merged `worktree-agent-*` branches deleted (the worktree dirs were already gone), `target/debug/incremental` (18 GB), `dist/` tarball, `.claude/delegate/` briefs and `/tmp/strata-*` test debris removed. Nothing else pending.

## Refactor second pass (evening)
- Progress and every commit: `ai-docs/research/refactor-survey.md` section 8. HEAD after `792720b` + the docs commit; `scripts/ci.sh` exit 0.
- HIP source dedup done (`shared_impl.rs`). Remaining: only the open list in section 8 (each item needs a user decision or a stronger gate).
- HIP `qwen3moe` model folded into `moe.rs` as `MoeFamily::Qwen3` (user go-ahead); ci.sh exit 0, real Qwen3-30B bit-identical and timing unchanged. `qwen3moe.rs` (only `Mat`/`ChunkWork` left) renamed `mat.rs`. User said items 2 and 3 of the open list are not worth doing; the next big step after this is crate unification (not started, wait for the user).
- Crate unification investigated (survey section 5) and decided: ADR 0026, shared host layer in four stages, crates stay separate. **Not built; the user will code it separately.** Do not start it unasked.

- ADR 0026 stage 1 built (neutral fixtures in `crates/strata-engine/tests/common/device/`; ci.sh exit 0, test list and spec-coverage identical). User asked "do the latest ADR"; stage 2 (`ExpertStats` once in `strata-engine`) built; stage 3 (`DeviceSeq` + generic server engine, real-file gates) not started.
- ADR 0026 stage 3 NOT started: the request paths diverge beyond the hook points (table in the ADR). Needs a user decision (stop / converge behaviour first / extract only the identical parts). Real-file baselines on `be348fb` must be captured before any stage-3 edit; keep scratch output off /tmp (EDQUOT).
- ADR 0026 stage 3: user chose "converge first"; wgpu engine converged to HIP's request path (3 changes, ADR has the log and gate evidence). The move itself (DeviceSeq trait + generic DeviceEngine) is NOT started; real recurrent gate not run (needs the 68 GB Swift pack or a qwen35moe file). Baselines: target/baseline/run.sh + base-*.txt.

- ADR 0026 FINISHED (user: "finish off ADR0026 autonomously"): stage 3 built as the request path only (`device_seq.rs`: `DeviceSeq` + `run_request`; no generic `DeviceEngine`, see the ADR for why and the small behaviour changes), stage 4 built (S19-R117: `auto` tries HIP, then wgpu, then CPU; skips deepseek4/41 by policy). Gates: ci.sh exit 0, real Qwen3-30B (hip, auto) and Swift qwen4exp (hip) byte-identical to the old binaries (`target/baseline/`, not committed). Nothing open in ADR 0026. Decision for the user: `auto` skips HIP for deepseek4/41 (slower than CPU, S24-R010); delete `auto_hip` in `device.rs` to undo.

- DSpark (user: "Go ahead"): built as ADR 0027 / spec S25 on the CPU engine (`strata-engine/src/deepseek4/dspark.rs`, taps in `deepseek4.rs`, `SeqLm::forward_batch_taps`, `CpuEngine::with_dspark`, `--dspark` / `model.dspark`). Real V4-Flash + real drafter (`/data/rusty-strata-models/dspark/`): text identical, acceptance up to 90%, but decode 20-45% slower (2 drafts) to 2-6x slower (5) because the target is disk-bound; stays opt-in, off by default. Nothing open except the optional ideas in the spec's last bullets. Scratch outputs `target/baseline/dsp-*.txt|log` (not committed).
