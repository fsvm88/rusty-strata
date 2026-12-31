# ADR 0037: the V3.2 lightning indexer on the HIP device

Status: retired (HIP removed, ADR 0061).

Decided: the `deepseek32` indexer (scores, top-k selection, selected-cell attention) ran on the device in fast mode.

Still holds: among equal scores (a ReLU score of exactly zero is common) the CPU engine takes the positions libstdc++'s
heap-based `partial_sort` leaves; a device selection that takes the lowest positions diverges from it at a tie on the
selection boundary.
