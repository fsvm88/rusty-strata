# ADR 0042: non-finite values on the HIP path

Status: the HIP part is retired (ADR 0061); the corrupt-scale rule and the request-level gate are live.

## Context
gpt-oss on HIP produced a rare non-finite attention output. The exact failing activation was never reproduced
(0 of 313 replayed requests); the machine has no ECC and has recorded GPU faults, so a bit flip is one hypothesis.

## Decision (live)
- An MXFP4 E8M0 scale byte of 255 (NaN by definition) contributes 0, on the CPU and on the device, to the bit (S01-R028,
  `strata-gguf/tests/mxfp4_corrupt_scale.rs`).
- A device result that is not finite fails the request (ADR 0041).

## Lessons for any new kernel
One `+inf` router logit turns every weight of the row into NaN unless non-finite logits are excluded from the maximum and
the sum. An attention row with no cells computes `0 * inf`: guard the `1/sum` and use a finite "no cells" sentinel.

## Alternatives
Clamping kernel outputs (hides the defect and changes numerics); relying only on the request gate (a wrong answer
becomes an error, but one bad logit still poisons the layer).
