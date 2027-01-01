# Session state

Short resume file: where things stand and what is open. Durable facts belong in `ai-docs/`; history is in git.

## Where things stand

- `retire-hip-wgpu` and `refactor/shared-vk-engine` are merged into `main` (2027-01-01, full CI passed before the
  merge), **not pushed**. Push only when asked.
- Shared-structure refactor done: `seq.rs` helpers and ADR 0062 (`VkEngine` trait, capabilities, `EngineMetrics`, one
  contract test, every engine figure on `/metrics`). One visible change: recurrent state left `kv_bytes` for
  `recurrent_state_bytes`. CI passes; real-file
  comparison with `main` in ADR 0062. ADR 0063: shared memory budget rules, and resizable expert
  pools in every MoE engine whose experts reach the card. The governor is on by default for pooled engines; on this
  card it slows `gpt-oss` 20B (62 to 54 tok/s) by leaving it short of room. The `gpt-oss` MXFP4 resize now copies
  the experts that fit (not yet run on the real file). - `strata.service` runs release `74b4b9c0` (Vulkan), installed 2026-12-31. The last HIP binary and config are kept as
  `strata.bak-2026-12-31` and `.hip-2026-12-31`.
- Real-file runs after the HIP/wgpu retirement: Qwen4 parity (two tokens), the device top-K A/B, and the 2026-12-31
  chat comparison of the refactor against `main` (ADR 0062 lists the families). NemoChonk was run before the conformance
  pass.

- 2026-12-31: per-model execution analysis in `ai-docs/research/execution-plans.md` (baselines, pseudocode, work list
  cheapest first; user's order). Items 1-3 done and committed (`gpt-oss` logit readback, kept copy staging, `qwen4exp`
  layer-major prefill to a 64k context); CI passed after them. Item 4 (hidden row stays on the card) done for `qwen3`,
  `qwen2moe`, Mixtral, `qwen35`; Item 5 done for dense `qwen3`/`qwen35`. Routed engines: ADR 0064 step A (one wait per
  routed layer) is done and reviewed, CI passed at `df80ad9b` (2027-01-01). Recommended next (awaiting the user's OK): defer step B,
  write the chunked prefill spec (work item 6); spec and failing tests before code. The installed
  service binary predates all of it.
- 2027-01-01: de-duplication queue in ADR 0065; items 1-7 done and committed. The rest is in the queue below.
- 2027-01-01: docs audit against the code done and committed (docs and two doc comments, no behaviour change). Its code
  findings are A1-A10 in the queue below. Full `scripts/ci.sh` was not run for it.
- 2027-01-01: first three queue batches done, each merged into `main` after `scripts/ci.sh` passed (not pushed):
  refusals and stale text, server API limits, memory budgets (P1, M5, slot estimate, host cache admit). Real files:
  `gpt-oss` pool resize (same text before and after), NemoChonk (card text matches the CPU engine, 32 tokens).
  Observed and not investigated: `/v1/chat/completions` on the real `gpt-oss` returns the raw
  `<|channel|>analysis<|message|>` markup in the reply.
- Small engine batch merged: env switches (A3), one submission per missed pooled expert (P3, not timed), `DontNeed`
  after upload (A10: resident memory after load and one reply, `qwen35` 9B 5.46 to 0.43 GB, `granite` 4.45 to 3.67 GB,
  same text).
- 2027-01-01: the four wrong-logit items are closed. Fix 11 and both `qwen35` gaps show no defect beyond activation-quantisation
  sensitivity (control and figures, one of them borderline, in `ai-docs/research/lessons.md`); Bonsai's zeros were a Hadamard block of 16,
  now refused.
- 2027-01-01: M1, M3 and M4 measured on the real Qwen4 (audit document): long-prefill time is mostly card time, no
  fast-path fallback from a partly empty pool, the 768 MiB headroom is applied in full.
- 2027-01-01: P4 (rows copied in and logits copied out within the compute submission: `qwen3-4b` about 0.13 ms a token)
  and bounded fence waits (S19-R038) merged.
- 2027-01-01: the VRAM governor acts between tokens (S19-R159), synthetic tests only. To check on a real file: another
  program taking VRAM during a long reply.
- **NO GPU WORK (2027-01-01, second desktop crash).** At 19:03:47 the compositor's submissions failed with ENOMEM while a
  capped `qwen35moe` 35B server was loading, although `scripts/gpu-guard.sh` never saw VRAM use above its 15,200 MiB
  limit (two identical loads just before had peaked at 11.6-12.0 GB). **The guard does not protect the desktop and the
  mechanism is not known.** No GPU job, CI included, while the desktop is in use, until the user decides otherwise.
- `qwen35moe` experts sharing one quantised input is merged (CI passed on it): 35B decode 42.4/45.1/45.2 against
  39.6/41.6/41.3 tok/s on `main` (one server run each, same text).
- `refactor/routed-gqa` (worktree `../rs-wt-gqa`, `ac854579`): cleanup 8 step 1, builds and passes clippy, **no test run**.
  Not merged.
- `fix/harmony-channels`: `gpt-oss` Harmony replies split into reasoning and content (S12a-R013), tested on constructed
  text only. **Not merged:** full CI needs the card. With the GPU hidden (`VK_DRIVER_FILES=/nonexistent`,
  `STRATA_REQUIRE_DEVICE=`) clippy, doctests and spec coverage pass and every failure is a device test in `strata-vulkan`
  or `strata-server`'s `vulkan_*` files, which fail instead of skipping without an adapter (worth fixing).
- `main` is not pushed. `strata.service` still runs the binary installed before today's changes.

## Queue

0a. **Real files refused at load** (found 2027-01-01): `gemma4` 26B head width 512 on Vulkan; Nemotron 3 Nano `Q5_1`
    on Vulkan; the Mixtral 8x7B file's one-tensor-per-expert layout on both engines. Each needs a decision: support or
    leave.

0. **`gpt-oss` replies** raw Harmony markup: fixed on `fix/harmony-channels`, to merge after a full CI run. Tool calls
   in that format are still not parsed.

One list, ranked by effort, lowest first (the user's order, 2027-01-01). Effort is a judgement from reading, not
measured. IDs: P and M in `ai-docs/research/execution-audit-2027-01-01.md`, A from the docs audit, fixes and cleanups
in ADR 0065, work items in `ai-docs/research/execution-plans.md`. Delete entries when done. Unmet requirements are marked
**Not met** in their specs and are not all listed here.

### Medium: several files, or a cause not yet known

1. **M8** Remainder: raise the device-MLA cap only with the user's OK for a long-context run (submissions are now bounded by position; not run near 12k).
2. **Memory plan** Whole-model plan before upload (S19-R053). Candidate, not picked by the user.

### Large: new kernels or a structural change; spec first

3. **P5** Not recommended: measured on `qwen3-4b`, host work between steps is about 100 us of 9.15 ms (greedy or sampled), so device top-K could gain about 1.5% at most. The user's call to drop it.
4. **P6** Remainder: other needless barriers; batch `qwen35moe` decode experts. The shared-input part is done, `qwen35moe` experts included.
5. **Resident KV window** (S07-R005). Candidate, not picked.
6. **Cleanup 8** (ADR 0065) One routed GQA engine for `qwen2moe`, Mixtral, `qwen3`; design in ADR 0065; step 1 on `refactor/routed-gqa`, untested.
7. **Work item 6** Chunked prefill for `lfm2`, `granite`, `gemma4`, `nemotron`; needs shared scratch.
8. **ADR 0064 step B** Route on the card; needs id-taking kernels. Deferral recommended, not decided.
9. **Work item 7** Tiled k-quant prompt GEMM and large chunks (`qwen3`, `qwen2moe`, `qwen35`); needs shared scratch.
10. **Work item 8** CPU computes missed `qwen3moe` experts. Not recommended: M6 measured the CPU (680-790 us an expert) no faster than loading it (about 560 us). The user's call to drop it.

### Very large: engine rewrites and high-risk restructuring

11. **Cleanup 9** (ADR 0065) Remove the repetition inside `qwen4.rs`; high risk.
12. **Device/CPU layer split** (S19-R071, R094). Candidate, not picked.
13. **Work item 9** `bailingmoe3` device graph.
14. **Work item 10** `nemochonk` native device graph.
