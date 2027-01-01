# ADR 0064: fewer submissions for routed layers

Status: **accepted** (user, 2027-01-01). Step A is being built; step B is not started.

## Context

A routed layer in `qwen3`, `qwen2moe` and Mixtral takes four submit-and-waits (prefix and router; read the route ids;
write the expert row indices; experts and combine); `qwen35`, `lfm2`, `granite`, `gemma4` and `nemotron` take three or
more. Each costs about 100 us and the card is idle in between (`research/execution-plans.md`).

## Decision

**Step A: one wait per routed layer, routing still on the host.** No new kernels, any pool size, bit-identical.

- The prefix submission copies the route ids into a host-cached mapped buffer, so they are read without a submission.
- The expert row indices are written into a mapped buffer the shaders read.
- The last expert batch of layer L and the prefix of layer L+1 are one submission; the last layer's goes with the head.
  Earlier batches still submit before the next `ensure` overwrites a slot.
- Merging the last batch is safe for the pool: the host waits on that submission before it reads layer L+1's ids, and
  only then loads experts.
- Positions and recurrent state advance only when every submission they depend on has finished, or the sequence is
  marked failed.

**Step B: route on the card when every expert is resident.** One submission per decode token. Rules to settle before
building it:

- Logits stay bit-identical at any pool size (ADR 0063, asserted by the contract test). The safer form is one id-taking
  kernel used by both paths, with only the source of the ids differing; `deepseek2`'s two paths differ and a shrink
  changed its text.
- Files whose expert types the id-taking kernel does not cover stay on step A.
- Route counts for all layers are read back after the token, or the governor loses its ranking.
- The pool is re-checked after every resize; not full means step A.

## Alternatives

- Step B only: skips every model whose experts do not all fit (`qwen3moe` 30B, likely `qwen35` 35B).
- The `qwen4exp` flag-and-event pattern: keeps the card busy across the host's step, but needs one command buffer per
  layer in flight and an event per layer. Worth it only if the one remaining wait still dominates after step A.

## Invalidation

A profile showing GPU time, not waits, dominates these engines after step A.
