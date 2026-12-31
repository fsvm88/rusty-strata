# ADR 0038: layer split for the gemma4 and nemotron_h_moe HIP engines

Status: retired (HIP removed, ADR 0061).

Decided: models larger than the card ran a set of layers on the device and the rest on the CPU engine, the layers chosen
by CPU bytes saved per device byte rather than as a leading prefix.

Still holds: in such a hybrid the CPU tail sets the speed (85% of the time in the measured case), so the CPU batched
forward (ADR 0039) was worth more than batching the device layers.
