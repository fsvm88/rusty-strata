# ADR 0053: on-device CPU/device expert split

Status: retired proposal (HIP removed, ADR 0061). Step 1 built a split kernel and a shadow check; neither exists now.

Proposed: apply the CPU/device expert split rule on the device so no host round trip is needed per layer.

Lessons: the host handshake was not a visible stall (the shared-expert chain filled it); the CPU join wait was the CPU
experts' own DRAM-bound time, so moving the split changes neither side's bytes.
