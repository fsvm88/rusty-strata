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

Items 1-17 and 21 are done (branches deleted; `50dba1d5` installed; decode cost in ADR 0067; `deepseek2` cap in S24-R031).

Suspected, not reproduced (found by reading, 2027-01-02): `kquant_matvec_ids.comp` steps activations by `cols / 256` a
slot, but `IQ4_NL` has 32-value blocks, so a `deepseek2` file with an `IQ4_NL` down matrix would read the wrong ones.

18. **KV cache window kept on the card** (`--kv-resident`, S07-R005; user: added). Spec first.
19. **Work item 7** built, **not run on a card** (S19-R194): `kquant_matvec_tiled`. 128-row pieces reverted
    (`7acb6a31`: A/B only with short prompts; needs a depth cap on the submission). Left: run `--test kquant_matvec_t`, the lib tests and the
    `the_tiled_kquant_product_against_the_per_row_one` bench, then real-file prompt speed before and after.
20. **Work item 8** (user: do it, in this order) the CPU computes missed experts. M6 found a CPU expert (680-790 us)
    slower than loading it (about 560 us): measure again before and after.
22. **Cleanup 9** remove the repetition inside `qwen4.rs`; high risk.
23. **Work item 10** `nemochonk` native device graph; very large.

### Later, if needed

- Device/CPU layer split (S19-R071, R094).
- An exact compact form for `Q5_1` and `Q5_0` experts (`Q5_0` repack plus a per-block offset): Nemotron 3 Nano,
  `gemma4` 26B and Mixtral 8x7B load on Vulkan since 2027-01-02 but run slower there than on the CPU. Not asked for.
- Make the device tests pass on lavapipe (120 of 382 run fail: `research/vulkan-engines.md`). Not asked for.

### Not queued

- A `dmem` cgroup limit (user: left out for now).
- The two desktop crashes are unexplained; nothing to do unless one recurs.
