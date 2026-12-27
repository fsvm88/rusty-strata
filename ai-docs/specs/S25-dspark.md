# S25 - DSpark drafter for `deepseek4` (removed)

Status: **removed on 2026-12-27** (the user's cleanup). It was built and tested (R001-R008, synthetic files; the real drafter bound and drafted) and
measured on the real files (R009): exact, and not a gain on this machine. The requirements and the code are in the git history up to `d00e30b0`.
Decision: [ADR 0027](../decisions/0027-dspark-drafter-for-deepseek4.md). Research and sources: [research/dspark.md](../research/dspark.md). No llama.cpp oracle
existed locally, so "matches llama.cpp" was never claimed; fidelity was judged by the acceptance rate on the real file.

## What was measured

- **R009 result (hand-run): not a gain here.** Real V4-Flash 0731 `UD-Q4_K_XL` (155 GB, 62 GB of RAM, so the run is **disk and page-cache bound**), real drafter, `strata serve --device cpu`, three chat prompts at
  temperature 0 (40, 56 and 40 new tokens; the third ended at 11), one server per configuration, run alternately (plain, 3, plain, 5, plain, 2), page cache not controlled between runs.
  - **The text is byte-identical to plain decoding in every run** (the invariant that matters, S06-R001).
  - **Acceptance (kept / proposed):** 2 drafts: 21/36, 36/40, 5/12; 3 drafts: 24/48, 41/45, 6/15; 5 drafts: 25/75, 44/60, 6/25. On the code prompt it is 90% (published: 0.46-0.76), so the structure and the unverified choices of
    `research/dspark.md` are not wrong enough to matter; the free-text prompts sit at the published level or below.
  - **Decode seconds per token (`(seconds - ttft) / tokens`), prompt 1 / 2 / 3:** plain 0.73 / 0.76 / 0.94, then 0.55 / 1.22 / 1.51, then 0.52 / 0.99 / 2.12; with `--lookup-draft 2`: 0.75 / 1.18 / 2.95; with 3: 2.24 / 1.32 / 2.55; with 5: 4.32 / 1.58 / 3.38.
    The plain runs themselves differ by up to 2x (cold or warm page cache), so only large differences mean anything: **with the drafter it is 20-45% slower at 2 drafts and 2-6x slower at 5**, on every prompt, including the 90%-accepted one.
  - **Why (measured, `strata-server/tests/dspark_real_routes.rs`, hand-run, removed with the drafter):** the target is bandwidth-bound and an MoE, and a verify window reads the *union* of its tokens' routed experts. On the real file (a 48-token greedy continuation, route probe on every
    layer, 43 layers, 6 experts per token) a window of 1 token touches 6.00 distinct experts per layer, of 2 tokens 9.79 (1.63x), of 3 tokens 13.11 (**2.19x**, what 2 drafts verify), of 4 tokens 16.03 (2.67x) and of 6 tokens 21.26 (**3.54x**, 5 drafts). A pass over 3 tokens
    thus reads about 2.2x the expert bytes of a plain step and, at the 50-90% acceptance above, gains about 2 tokens: no net win when the bytes come off a disk, and a loss beyond that. The published gains are on machines where the model fits in memory and a window costs about one
    step. A machine with the 155 GB in RAM (or a smaller V4-family model) is where it could pay; none is available here. (The arithmetic of "about 2 tokens" uses the measured acceptance; the end-to-end slowdown above is the measurement, the amplification is its explanation.)
  - **Confidence-threshold sweep (same three prompts, same method, alternating with two plain runs; `--spec-min-p` is the cut of R005).** The cut raises acceptance and does not buy speed. Accepted / proposed: 2 drafts with `p_min` 0.6: 20/24, 36/40, 5/12;
    3 drafts with 0.8: 19/22, 36/41, 5/10; 2 drafts with 0.8: 18/19, 33/34, 5/8. Decode seconds per token, prompt 1 / 2 / 3: plain 1.19 / 1.34 / 1.56 and 1.14 / 1.21 / 1.50 (the page cache was colder than in the first series); 2 drafts at 0.6: 1.85 / 1.17 / 3.01;
    3 drafts at 0.8: 1.13 / 1.28 / 3.12; 2 drafts at 0.8: 2.18 / 1.55 / 2.38. **At best parity on the first two prompts and about 2x slower on the third**; the text is identical to plain decoding in every run. Short blocks do not escape the cost of a verify window (a 2-token window already reads
    1.63x the experts of one, measured above), and the cut cannot predict the free-text prompts' rejections early enough.
  - Not measured, and not worth it here: a warm, controlled-cache comparison (the 155 GB cannot be cached in 62 GB), the BF16 drafter (same experts-read argument), varying the two unverified choices of `research/dspark.md` (acceptance already matches the published range, and a better drafter cannot undo the 2-3.5x expert reads).
