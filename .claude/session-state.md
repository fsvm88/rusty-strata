# Session state

Short resume file: where things stand and what is open. Durable facts belong in `ai-docs/`; history is in git.

## GPU use

The user allowed GPU runs again on 2027-01-01; `feat/vram-gate` passed full CI and real-file runs with the desktop up
(ADR 0067, "Card runs"). Still: one GPU job at a time, never a large model through an uncapped harness (`moe_real`),
sub-agents get no GPU access. Neither of the day's two desktop crashes is explained.
Seen in those runs, not looked into: the governor logs `others_mib=18` with about 2,200 MiB held by the desktop (the
driver's budget seems to exclude other programs, so the grow margin cannot see it; shrinking uses the free figure);
lowering the `gpt-oss` reserve from 1,500 to 768 made its pool smaller (perhaps `MxPool::resize` acts on a figure that
does not yet show the old stacks as freed).

## Branches

| Branch | State | To merge |
|---|---|---|
| `main` | Holds `feat/vram-gate` (ADR 0066, ADR 0067, floor 768 MiB), not pushed past `4a6da106`. Full CI and real files (Qwen3.6-35B, Qwen4 35B, `gpt-oss` 20B, LFM2, `qwen3` 4B) passed on the card | push when the user asks |
| `feat/vram-gate` | Merged into `main` | can be deleted |
| `fix/harmony-channels` | Merged into `main` (S12a-R016); one real `gpt-oss` reply split correctly | can be deleted |
| `refactor/routed-gqa` | Merged into `main` (cleanup 8 step 1; no real-file run, speed unmeasured) | can be deleted with worktree `../rs-wt-gqa` |
| `refactor/shared-vk-engine` | Already merged | can be deleted |

`strata.service` runs `main` at `ba8eccd9`, installed 2027-01-01 (previous binary: `/usr/local/bin/strata.bak-2027-01-01`). The two later merges are not installed.
Checked after install: it loads and answers, 14,499 MiB of the card in use, warm decode 62-73 tok/s on a 42-token prompt
with 318 tokens out (4 requests, first one cold at 37.9; no old-binary figure for the same request).

## What `main` gained on 2027-01-01

Refusals and stale text; server API limits; memory budgeting (pool sizing, slot estimates); wrong-logit items closed (no
defect beyond quantisation sensitivity, `ai-docs/research/lessons.md`); bounded fence waits; P2, P3, P4, most of P6;
in-request VRAM governor (synthetic tests only); layer-major prefill to 128k; bounded `deepseek2` submissions.
Measurements M1-M7: `ai-docs/research/execution-audit-2027-01-01.md`.

## Queue

Ranked by effort, lowest first (the user's order). IDs: P and M in the execution audit, cleanups in ADR 0065, work items
in `ai-docs/research/execution-plans.md`. Delete entries when done.

### Before anything else

1. Left open on the governor: a pass's own scratch relies on the 256 MiB above the floor (unmeasured); dense weights are
   one allocation each; the floor is not proven to be enough. The service asks for a 500 MiB reserve and gets 1,024 MiB
   (about 1,792 with `qwen4exp`'s prompt headroom, against 1,268 before): expert cache is lost; the decode cost is not
   measured against the old binary.
   Offered, not decided: a `dmem` cgroup limit (the controller is present); lavapipe (`vulkan-swrast`) to run the device
   code without the card.

### Open work

3. **P6** remainder: other needless barriers.
4. **Cleanup 8** one routed GQA engine for `qwen2moe`, Mixtral, `qwen3` (step 1 done; steps 2-3: design in ADR 0065).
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
