# ADR 0054: software programmatic-dependent-launch for the HIP decode chain

Status: retired proposal, never built (HIP removed, ADR 0061).

Proposed: any-order launches with device completion flags to shorten dependent-launch gaps.

Measured in a micro-benchmark: the gain (about 1 us a link) exists only for grids of a few hundred blocks and vanishes on
large ones; the kernels' busy time alone already exceeded the reference's whole token, so no launch-side lever could
close the gap.
