# 0027: DSpark block drafter for `deepseek4`

Status: **removed** (built, measured slower, deleted with `--dspark` and `model.dspark`).

**Decided:** draft several tokens with DeepSeek's drafter and verify them in one pass, to share expensive weight reads.

**Result worth keeping:** acceptance was 40-90% and the text identical, but decode was 20-45% slower with 2 drafts and
2-6x slower with 5, because a verify window of a disk-bound MoE reads several times the expert bytes of a plain step
(2.19x the distinct experts per layer for a 3-token window, 3.54x for 6). Revisit only if the whole target fits in RAM.
