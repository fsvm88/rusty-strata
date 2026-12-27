# Function by function: the readers' notes behind section 14

Raw notes of the survey of 2026-12-27 (`../refactor-survey.md`, section 14), on `8df25228`. Five Claude sub-agents read the 655 functions of 40 lines or
complexity 10 and more outside `strata-gpu`, the test kit and `strata-reference`.

**These are claims, not results.** Nothing here was built or run, "BUG" included. What was checked afterwards is marked R or C in section 14; where the two
differ, section 14 is right. Known difference: H22 (`strata-hip-engines.md`) describes the effect of the double recording less exactly than A3 there.

- `verdicts.tsv`: one line per function: `ok`, `extract` or `bug?`, with the finding or a short reason.
- `strata-engine.md` (E), `strata-hip-engines.md` (H: model4, model35, moe, mat, expert placement, host cache, offload), `strata-hip-wrappers.md` (W: lib, batch,
  gemm and the small engines), `strata-server.md` (S), `cli-gguf-tok-vulkan.md` (R): per finding the sites, a helper's signature, the test cases it allows,
  the change in behaviour and whether the path is hot.

Line numbers are those of `8df25228`. Delete this folder when the work of section 14 is done.
