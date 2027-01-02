# Session state

Short resume file: where things stand and what is open. Durable facts belong in `ai-docs/`; history is in git.

## GPU use

The user allowed GPU runs again on 2027-01-01; `feat/vram-gate` passed full CI and real-file runs with the desktop up
(ADR 0067, "Card runs"). Still: one GPU job at a time, never a large model through an uncapped harness (`moe_real`),
sub-agents get no GPU access. Neither of the day's two desktop crashes is explained.
`others_mib` and the `gpt-oss` pool oddities seen then are explained and fixed (S19-R184, R189).

## Branches and install

`main` was pushed up to the queue commit (`580b2153`); later commits are local. The `hip60-*` opencode worktrees hold
commits found nowhere else (retired backend): do not remove them without asking.

`strata.service` runs `50dba1d5`, installed 2027-01-02 (previous binaries: `/usr/local/bin/strata.bak-ba8eccd9` with the
governor, `strata.bak-2027-01-01` without it). It loads and answers with 1,024 MiB kept.

## Running the queue (user's goal, 2027-01-01)

Work through every item. The desktop is in use. Before each launch on the card, check that the governor is in that
model's allocation path and responds (`scripts/gov-check.sh`). Use Haiku sub-agents where useful (no card access for
them; writers get their own worktree and target directory). One cargo build at a time, under `nice`. Do not push.
Only item 2 installs; later installs are the user's call.

## Queue

Ranked by effort, lowest first (the user's order; effort is a judgement). Re-ranked 2027-01-01. IDs: P and M in the
execution audit, cleanups in ADR 0065, work items in `ai-docs/research/execution-plans.md`. Delete entries when done.

Items 1-11 are done (branches deleted; `50dba1d5` installed; decode cost in ADR 0067; `deepseek2` cap in S24-R031).

12. **Refused files**, what is left: the Mixtral 8x7B file (per-expert tensor layout on both engines, then a `Q2_K`
    kernel, an `F16` router and a `Q3_K` to `Q6_K` repack on Vulkan). Nemotron 3 Nano and `gemma4` 26B load since
    2027-01-02 but run slower than on the CPU (their `Q5_1`/`Q5_0` experts take far more than their file size on the
    card): an exact compact form for both (`Q5_0` repack plus a per-block offset) is the way out.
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
- Make the device tests pass on lavapipe (120 of 382 run fail: `research/vulkan-engines.md`). Not asked for.

### Not queued

- A `dmem` cgroup limit (user: left out for now).
- The two desktop crashes are unexplained; nothing to do unless one recurs.
