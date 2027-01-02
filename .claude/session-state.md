# Session state

Short resume file: where things stand and what is open. Durable facts belong in `ai-docs/`; history is in git.

## GPU use

The user allowed GPU runs again on 2027-01-01; `feat/vram-gate` passed full CI and real-file runs with the desktop up
(ADR 0067, "Card runs"). Still: one GPU job at a time, never a large model through an uncapped harness (`moe_real`),
sub-agents get no GPU access. Neither of the day's two desktop crashes is explained.
`others_mib` and the `gpt-oss` pool oddities seen then are explained and fixed (S19-R184, R189).

## Branches and install

`origin/main` was at `852cbbbf` on 2027-01-02 (docs commits after it are local). The `hip60-*` opencode worktrees hold
commits found nowhere else (retired backend): do not remove them without asking.

`strata.service` runs `50dba1d5`, installed 2027-01-02 (everything after it on `main` is not installed) (previous binaries: `/usr/local/bin/strata.bak-ba8eccd9` with the
governor, `strata.bak-2027-01-01` without it). It loads and answers with 1,024 MiB kept.

## Queue

The queue of 2027-01-01 is worked through. Two items ended without their gain: CPU computation of missed experts
(S19-R196, off by default) and the `nemochonk` card graph (opt-in, about half the offload's speed). Rules that still hold:
before each launch on the card, check that the governor is in that model's allocation path and responds
(`scripts/gov-check.sh`); one cargo build at a time, under `nice`; do not push or install unless asked.

Not recorded as run on the card: the `nemochonk` store drop-and-return test (S27-R046), the graph's tests after the
64-lane `stream_read` change (S27-R032), and the bit-parity test of the tiled k-quant product (S19-R194).

### Later, if needed

- Device/CPU layer split (S19-R071, R094).
- `nemochonk` card graph: worth more work only if it may give up the CPU's bits; tiled attention and the round-trip
  work are unbuilt (`research/nemochonk-device-graph.md`).
- An exact compact form for `Q5_1` and `Q5_0` experts (`Q5_0` repack plus a per-block offset): Nemotron 3 Nano,
  `gemma4` 26B and Mixtral 8x7B load on Vulkan since 2027-01-02 but run slower there than on the CPU. Not asked for.
- Make the device tests pass on lavapipe (120 of 382 run fail: `research/vulkan-engines.md`). Not asked for.

### Not queued

- A `dmem` cgroup limit (user: left out for now).
- The two desktop crashes are unexplained; nothing to do unless one recurs.
