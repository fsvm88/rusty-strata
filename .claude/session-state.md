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

## Branches and install

`main` is pushed and matched `origin/main` on 2027-01-01, before this queue was written. It holds the governor (ADR 0066,
0067), the Harmony split (S12a-R016) and cleanup 8 step 1; all passed full CI on the card.
`feat/vram-gate`, `fix/harmony-channels`, `refactor/routed-gqa` (worktree `../rs-wt-gqa`) and `refactor/shared-vk-engine`
are merged. The `hip60-*` opencode worktrees hold commits found nowhere else (retired backend): do not remove them
without asking.

`strata.service` runs `ba8eccd9`, installed 2027-01-01 (previous binary: `/usr/local/bin/strata.bak-2027-01-01`): the
two later merges and the load-log fix are not installed.
Checked after that install: it loads and answers, 14,499 MiB of the card in use, warm decode 62-73 tok/s on a 42-token
prompt with 318 tokens out (first request cold at 37.9; no old-binary figure for the same request).

## Running the queue (user's goal, 2027-01-01)

Work through every item. The desktop is in use. Before each launch on the card, check that the governor is in that
model's allocation path and responds (`scripts/gov-check.sh`). Use Haiku sub-agents where useful (no card access for
them; writers get their own worktree and target directory). One cargo build at a time, under `nice`. Do not push.
Only item 2 installs; later installs are the user's call.

## Queue

Ranked by effort, lowest first (the user's order; effort is a judgement). Re-ranked 2027-01-01. IDs: P and M in the
execution audit, cleanups in ADR 0065, work items in `ai-docs/research/execution-plans.md`. Delete entries when done.

1. **Housekeeping:** delete the merged branches and `../rs-wt-gqa`.
2. **Install** current `main` into `strata.service`.
3. **Decode cost of the larger reserve:** same requests on the old binary (`/usr/local/bin/strata.bak-2027-01-01`) and on the
   new one.
4. **Lavapipe** (user: may be installed, `vulkan-swrast`): run the device code without the card. First check that the
   engine still picks the real card with both drivers present.
5. **`deepseek2` device-attention cap** (user: raise it, by estimate). First guess 2.5 GiB, which covers V2-Lite at 32k
   (2,425 MiB). The last raised-cap run at 16k reset the compute ring; submissions have since been bounded by chunk size,
   untested past 7.5k. Run rising lengths on the card, and check what happens when the governor refuses the buffers.
6. **P5** device top-K outside `qwen4exp`: build and measure.
7. **Governor oddities:** `others_mib=18` while the desktop holds about 2,200 MiB; a lower `gpt-oss` reserve once gave a
   smaller pool; a refused `gpt-oss` grow leaves uneven layers.
8. **Governor on a real file:** a shortage inside a request (evict and retry), and the give-back of S19-R188.
9. **P6** remainder: other needless barriers.
10. **Governor margin:** measure a pass's own scratch against the 256 MiB above the floor, and reserve it if it does not
    fit.
11. **`gpt-oss` tool calls** in Harmony form are not parsed.
12. **Refused files:** `gemma4` 26B head width 512 on Vulkan; Nemotron 3 Nano `Q5_1` on Vulkan; the Mixtral 8x7B file's
    one-tensor-per-expert layout on both engines.
13. **Dense weights** are one allocation each: pool them as the experts are.
14. **Cleanup 8** steps 2-3: one routed GQA engine for `qwen2moe`, Mixtral, `qwen3` (design in ADR 0065).
15. **ADR 0064 step B** (user: queued): route on the card when every expert is resident. Rerun its profile first.
16. **Whole-model memory plan** (S19-R053; user: added). Spec first.
17. **Work item 6** chunked prefill for `lfm2`, `granite`, `gemma4`, `nemotron` (start with `gemma4`).
18. **KV cache window kept on the card** (`--kv-resident`, S07-R005; user: added). Spec first.
19. **Work item 7** tiled k-quant prompt GEMM and large chunks (`qwen3`, `qwen2moe`, `qwen35`); after cleanup 8.
20. **Work item 8** (user: do it, in this order) the CPU computes missed experts. M6 found a CPU expert (680-790 us)
    slower than loading it (about 560 us): measure again before and after.
21. **Work item 9** `bailingmoe3` device graph.
22. **Cleanup 9** remove the repetition inside `qwen4.rs`; high risk.
23. **Work item 10** `nemochonk` native device graph; very large.

### Later, if needed

- Device/CPU layer split (S19-R071, R094).

### Not queued

- A `dmem` cgroup limit (user: left out for now).
- The two desktop crashes are unexplained; nothing to do unless one recurs.
