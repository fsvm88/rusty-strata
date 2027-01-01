# Session state

Short resume file: where things stand and what is open. Durable facts belong in `ai-docs/`; history is in git.

## Read first: no GPU work until the user says so

The desktop session crashed twice on 2027-01-01 while large models were loading (the second time under a 12,000 MiB
server cap; kernel: `Not enough memory for command submission`, `Failed to pin framebuffer: -ENOMEM`). The card drives
the desktop. `scripts/ci.sh` uses the card too. The user rejects an outside watchdog: allocations are checked in the
program (`feat/vram-gate`). When the user allows a GPU run, prefer it with the desktop stopped
(`sudo systemctl stop cosmic-greeter` from a text console); order: small synthetic tests, full CI, a small real model,
the 35B last. Never load a large model through an uncapped harness (`moe_real`). Sub-agents get no GPU access.

CPU-only runs are possible with `VK_DRIVER_FILES=/nonexistent VK_ICD_FILENAMES=/nonexistent STRATA_REQUIRE_DEVICE=`, but
the device tests then fail instead of skipping (worth fixing), so that is not a passing CI.

## Branches

| Branch | State | To merge |
|---|---|---|
| `main` | Pushed as of `4a6da106`; the last code on it passed full CI | - |
| `feat/vram-gate` | Admission of every device allocation (ADR 0066) and the governor making room (ADR 0067, S19-R180..R188). Lints and device-free tests pass; **no device code has run** | full CI on the card, then a real model |
| `fix/harmony-channels` | `gpt-oss` Harmony replies split into reasoning and content (S12a-R013). Constructed text only | full CI on the card |
| `refactor/routed-gqa` | Cleanup 8 step 1 (worktree `../rs-wt-gqa`). Builds and passes clippy, **no test run** | full CI, then steps 2-3 (design: ADR 0065) |
| `refactor/shared-vk-engine` | Already merged | can be deleted |

`strata.service` runs a release installed before 2027-01-01's work: none of it is live.

## What `main` gained on 2027-01-01

Refusals and stale text; server API limits; memory budgeting (pool sizing, slot estimates); wrong-logit items closed (no
defect beyond quantisation sensitivity, `ai-docs/research/lessons.md`); bounded fence waits; P2, P3, P4, most of P6;
in-request VRAM governor (synthetic tests only); layer-major prefill to 128k; bounded `deepseek2` submissions.
Measurements M1-M7: `ai-docs/research/execution-audit-2027-01-01.md`.

## Queue

Ranked by effort, lowest first (the user's order). IDs: P and M in the execution audit, cleanups in ADR 0065, work items
in `ai-docs/research/execution-plans.md`. Delete entries when done.

### Before anything else

1. Run `feat/vram-gate` on the card (needs the user's OK).
2. Left open on that branch: a pass's own scratch relies on the 256 MiB above the floor (unmeasured); dense weights are
   one allocation each; the floor is not proven to be enough. The service asks for a 500 MiB reserve and gets 1,280 MiB
   (about 2,048 with `qwen4exp`'s prompt headroom, against 1,268 before): expert cache and likely decode speed are lost.
   Offered, not decided: a `dmem` cgroup limit (the controller is present); lavapipe (`vulkan-swrast`) to run the device
   code without the card.

### Open work

3. **P6** remainder: other needless barriers.
4. **Cleanup 8** one routed GQA engine for `qwen2moe`, Mixtral, `qwen3` (step 1 on its branch).
5. **Work item 6** chunked prefill for `lfm2`, `granite`, `gemma4`, `nemotron` (start with `gemma4`).
6. **Work item 7** tiled k-quant prompt GEMM and large chunks (`qwen3`, `qwen2moe`, `qwen35`); after cleanup 8.
7. **Work item 9** `bailingmoe3` device graph. **Work item 10** `nemochonk` native device graph.
8. **Cleanup 9** remove the repetition inside `qwen4.rs`; high risk.
9. `gpt-oss` tool calls in Harmony form are not parsed.
10. Real files refused at load: `gemma4` 26B head width 512 on Vulkan; Nemotron 3 Nano `Q5_1` on Vulkan; the Mixtral
    8x7B file's one-tensor-per-expert layout on both engines.

### Waiting on the user

- Not picked: whole-model memory plan (S19-R053), resident KV window (S07-R005), device/CPU layer split (S19-R071, R094).
- ADR 0064 step B: deferral recommended, not decided.
- Drop P5 (at most about 1.5% to gain) and work item 8 (the CPU is no faster than loading)?
- M8: raising the `deepseek2` device-attention cap needs a long-context run on the card.
- To check on a real file when the card is free: the governor shrinking during a reply.
