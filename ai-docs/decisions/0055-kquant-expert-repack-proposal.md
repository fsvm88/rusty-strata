# ADR 0055: aligned repack of the Q6_K/Q5_K expert weights

Status: retired proposal, never built (HIP removed, ADR 0061).

Proposed: repack K-quant expert blocks to aligned loads at upload, keeping the arithmetic.

Lesson: the estimate from per-launch bytes (~7%) ignored the fixed ramp/tail of a small kernel; the realistic figure was
2-3%, not worth a second expert layout across upload, host cache and placement.
