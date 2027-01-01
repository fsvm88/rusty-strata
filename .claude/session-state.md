# Session state

Short resume file: where things stand and what is open. Durable facts belong in `ai-docs/`; history is in git.

## Where things stand

- `retire-hip-wgpu` is merged into `main`. Current work: branch `refactor/shared-vk-engine`, **not pushed**. Push only
  when asked.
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
  write the chunked prefill spec (item 6); spec and failing tests before code. The installed
  service binary predates all of it.
- 2027-01-01: de-duplication queue in ADR 0065 (user set it; easiest first), before chunked prefill. Items 1-7 done and committed.
  Next, in order: ADR 0065 fixes 10 (slot estimate) and 11
  (lfm2/granite logit gap), then ADR 0065 items 8 and 9 (design in the ADR first).
- 2027-01-01: docs audit against the code done and committed (docs and two doc comments, no behaviour change). Its code
  findings are A1-A10 below, not yet ordered against the queue above. Full `scripts/ci.sh` was not run for it.

## Open items

**Execution audit queue** (2027-01-01, details and evidence in `ai-docs/research/execution-audit-2027-01-01.md`; not
ordered by the user yet). Nothing run or measured.

- Code: **P1** pool sizing ignores the pool's current bytes; **P2** per-layer `gpt-oss` scratch takes
  about 1.1 GiB from its expert pool (may not be enough alone: M5 first); **P3** three waits per missed pooled expert; **P4** extra upload and logits
  waits; **P5** no device top-K outside `qwen4exp`; **P6** barrier after every dispatch; **P7** stale comments.
- Measure: **M1** unexplained `qwen4exp` 32k prefill time (daily driver); **M2** one-submit engines near 2x their floor;
  **M3** `qwen4exp` fast-path fallbacks; **M4** prefill headroom figure; **M5** how short `gpt-oss` is (before P1/P2); **M6**
  `qwen3moe` CPU misses against upload; **M7** layer-major limits; **M8** 1 GiB device-MLA cap.

- Prefill logits of the real `lfm2` (LFM2.5-8B) and `granite` (4.0-h-tiny) files differ from the CPU engine by rel 3.177e-1
  and 1.239e-1 on the 5-token prompt; greedy tokens agree. Same before ADR 0065; cause not looked for.
- `slot_bytes_estimate` of `granite`, `nemotron` and `lfm2` counts recurrent state at 8 bytes per byte of state, about
  8x too much (found by reading, 2027-01-01; kept by the ADR 0065 refactor; `row_state::slot_estimate`).

- **`qwen35moe` real-file test fails** (`moe_real`, Qwen3.6-35B UD-IQ2_M): greedy step 1 differs (11 against 13), prefill
  rel 7.6e-2. Same at `034da2c2`; found 2027-01-01, cause not looked for.
- **`qwen35` 9B real-file parity fails past a few tokens** (70-token prompt, ctx 256: top-1 65 against 77, rel 3.8e-2).
  Same at `034da2c2`; the default 5-token check passes.

Unmet requirements are marked **Not met** in their specs; this list is only what is worth doing next.

1. **VRAM governor adjustment between tokens** (S19-R159), queued by the user, not started. The Vulkan `qwen4exp`
   governor acts between requests only, so another program gets no VRAM back during a long reply. It has to act at
   decode steps and prompt pieces (rate-limited) and must not change replies.
2. **File rope scaling on Vulkan** (found by reading, not run): `qwen4exp` and `qwen35`/`qwen35moe` do not read a file's
   `rope.scaling.*` keys, the CPU engine does. Apply or refuse.
3. `HostCache::admit` (`strata-vulkan/src/qwen4_host_cache.rs`): `dropped` is computed backwards and is always 0, so an
   expert can be refused after a successful shrink.
4. `limit_inference` (`strata-server/src/router.rs`) releases its permit when the response head returns, so open streams
   do not count against the request cap, against its own comment.
5. `engine_scope` in `strata-server/src/device.rs:428`: `nemotron_h_moe`, `lfm2moe`, `granitehybrid` and `bailingmoe3`
   are missing from its list, so their refusals say f16/int8/q4_0/k8v4 KV work there (they are f32 only). The other
   branch cites stale queue item numbers.
6. Vulkan fence waits have no bound (S19-R038).
7. S06-R030 is defined twice (prompt lookup, in-file MTP block), so the coverage count hides one requirement.

Found by the 2027-01-01 docs audit (read in the code, none run):

- **A1.** `GET /props?model=<alias>` answers 404 (`strata-server/src/info.rs`, S15-R020).
- **A2.** `GET /v1/models` lists aliases without `alias_of` (`info.rs`, S12).
- **A3.** `STRATA_VK_PTQ1`, `STRATA_VK_QUEUE`, `STRATA_Q4_SPIN_THREADS`, `STRATA_SNAPSHOT_MIB` bypass `strata_gguf::switch`
  (S13-R007).
- **A4.** Stale text in code: `Engine::resize_expert_cache`'s default error (`strata-server/src/engine.rs:420`, user-facing)
  names `--vram-elastic` and `--serve`, which do not exist; `launch --kv` help lists three of the five formats; a
  comment in `strata-server/src/vulkan.rs` (near line 1662) compares with the removed wgpu engine.
- **A5.** `POST /v1/vram` with no `reserve_mib` resizes with a reserve of 0 (`admin.rs`). Check that this is intended.
- **A6.** Auth (`strata-server/src/auth.rs`): a wrong `Authorization: Bearer` with a right `x-api-key` gives 401; S12-R010
  names both headers. Decide whether either should be enough.
- **A7.** A Hadamard-folded `llama` MoE file loads unfolded: `Arch::from_gguf` returns `Mixtral` before the folded check
  (`strata-engine/src/arch.rs:171-183`, S17-R009).
- **A8.** `gpt-oss` does not refuse `ffn_gate_inp_shexp` or the shared-expert biases (`gptoss.rs`
  `reject_unsupported_tensors`, S17e-R003).
- **A9.** The `DenseLlama` error's architecture list omits `bailingmoe3`, `granitehybrid`, `nemotron_h_moe`, `lfm2moe`,
  `gemma4` and `nemochonk` (`arch.rs:83`).
- **A10.** Only the folded `qwen35` Vulkan engine advises `DontNeed` on tensors it has uploaded (`engine.rs`
  `release_mapped`), so the other engines may keep the file's pages resident. Resident memory not measured.

With item 4: there is also no body read deadline (S12-R018), so 32 stalled uploads hold every inference permit.

Candidates the user has not picked: device/CPU layer split (S19-R071, R094), resident KV window (S07-R005), whole-model
memory plan before upload (S19-R053).
