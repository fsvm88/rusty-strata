# ADR 0034: grouped expert launches for MoE prompt chunks

Status: retired (HIP removed, ADR 0061).

Decided: in a prompt chunk, run the routed experts grouped by expert, so each expert's weights are decoded once for all
the tokens that chose it, instead of once per (token, slot) pair.

Still holds: it is the right shape for MoE prefill (the CPU engine groups the same way, ADR 0039); with 16-token chunks
there is about one pair per expert and nothing to share, so the chunk length matters first.
