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
  the experts that fit (not yet run on the real file). Open: Bonsai returns zero logits on a
  synthetic 2-bit file (ADR 0062).
- `strata.service` runs release `74b4b9c0` (Vulkan), installed 2026-12-31. The last HIP binary and config are kept as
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

## Queue

One list, ranked by effort, lowest first (the user's order, 2027-01-01). Effort is a judgement from reading, not
measured. IDs: P and M in `ai-docs/research/execution-audit-2027-01-01.md`, A from the docs audit, fixes and cleanups
in ADR 0065, work items in `ai-docs/research/execution-plans.md`. Delete entries when done. Unmet requirements are marked
**Not met** in their specs and are not all listed here.

### Small: a few functions or one probe, with a test

1. **A3** `STRATA_VK_PTQ1`, `STRATA_VK_QUEUE`, `STRATA_Q4_SPIN_THREADS`, `STRATA_SNAPSHOT_MIB` bypass `strata_gguf::switch` (S13-R007).
2. **M3** Count `qwen4exp` fast-path fallbacks with a partly empty pool.
3. **M4** Reconcile the `qwen4exp` prefill headroom: recorded budgets differ by 195 MiB, not 768.
4. **P3** A missed pooled expert costs three submit-and-waits (`pooled.rs:183-210`).
5. **P4** Dense and hybrid decode wait separately for the row upload and the logits copy.
6. **A10** Only the folded `qwen35` engine advises `DontNeed` after upload: add to the others and measure resident memory.

### Medium: several files, or a cause not yet known

7. **P2** Share `gpt-oss` scratch across layers (about 1.1 GiB); may not be enough alone (M5). Prerequisite for larger chunks.
8. **Fix 11** (ADR 0065) Real `lfm2` and `granite` prefill logits differ from the CPU engine (rel 3.177e-1, 1.239e-1; greedy tokens agree).
9. **qwen35moe failure** `moe_real` on Qwen3.6-35B: greedy step 1 differs (11 against 13), prefill rel 7.6e-2.
10. **qwen35 9B failure** 70-token prompt: top-1 65 against 77, rel 3.8e-2.
11. **Bonsai zero logits** on a synthetic 2-bit file (ADR 0062).
12. **Fence waits** have no bound (S19-R038).
13. **M6** CPU compute against upload for a missed `qwen3moe` expert; decides work item 8.
14. **M8** Is the 1 GiB device-MLA cap needed? Measure V2-Lite at 16k and 32k.
15. **M7** Layer-major prefill above 64k context and 12,288 rows.
16. **M1** Find where the `qwen4exp` 32k prefill time goes (about 11 of 17 s unexplained); daily driver.
17. **M2** Per-dispatch timestamps for the one-submit engines that run near 2x their floor.
18. **Memory plan** Whole-model plan before upload (S19-R053). Candidate, not picked by the user.

### Large: new kernels or a structural change; spec first

19. **P5** Device top-K outside `qwen4exp`.
20. **P6** Drop needless barriers; batch `qwen35moe` decode experts. After M2.
21. **VRAM governor between tokens** (S19-R159), queued by the user: act at decode steps and prompt pieces without changing replies.
22. **Resident KV window** (S07-R005). Candidate, not picked.
23. **Cleanup 8** (ADR 0065) One routed GQA engine for `qwen2moe`, Mixtral, `qwen3`; design in the ADR first.
24. **Work item 6** Chunked prefill for `lfm2`, `granite`, `gemma4`, `nemotron`; needs shared scratch.
25. **ADR 0064 step B** Route on the card; needs id-taking kernels. Deferral recommended, not decided.
26. **Work item 7** Tiled k-quant prompt GEMM and large chunks (`qwen3`, `qwen2moe`, `qwen35`); needs shared scratch.
27. **Work item 8** CPU computes missed `qwen3moe` experts. After P3 and M6.

### Very large: engine rewrites and high-risk restructuring

28. **Cleanup 9** (ADR 0065) Remove the repetition inside `qwen4.rs`; high risk.
29. **Device/CPU layer split** (S19-R071, R094). Candidate, not picked.
30. **Work item 9** `bailingmoe3` device graph.
31. **Work item 10** `nemochonk` native device graph.
