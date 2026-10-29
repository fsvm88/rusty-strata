# 0010: MoE routing on the device: CPU tie order, a probability margin at layer level

Status: **accepted for the test-only G2 harness** (spec S19 G2, S19-R013..R019). Not a backend; no engine path uses it.

## Context

S19 G2 puts a MoE feed-forward (router, softmax, top-k, renormalisation, expert matvecs) in the same single-submission token
graph as attention (S19-R001). The device's expert ids then never reach the host inside a token. The CPU reference decides
the top-k in `strata_engine::moe::route_traced`: softmax in f64 for the sum, then `top_k`, which sorts by probability with
the lower index first on equal values. On the device the softmax sum is f32, and an F32 router dot is summed in a
different order (S19-R013). Two experts whose probabilities are closer than that rounding can swap places, so exact
equality of the selection is not a property the device can promise without an f64 sum (WGSL has no portable f64).

## Decision

1. **Tie order is the CPU's.** The device's top-k selects, in each of `k` rounds, the largest unselected probability and
   on equal values the lower index (S19-R014). This is the order of `moe::top_k`, so for identical probabilities the
   device and the engine choose identically. The per-op test checks exact slot order on host logits, including exact
   ties at the k/(k+1) boundary, ties across the 512 experts of a qwen35moe-sized router, `k == E` and all-equal logits.
2. **The layer-level rule is a margin.** A device selection is accepted when it is a top-k of the CPU probabilities up to
   `ROUTE_MARGIN = 1e-5` (absolute): every selected probability is at least every unselected one minus the margin
   (S19-R019). Outside the margin the test fails. Inside the margin a different set is a counted **routing flip**, and the
   CPU reference then follows the device's selection for the rest of the token, so the expert arithmetic is compared on
   the same experts. An exact tie is accepted in either order by this rule; the per-op test is what fixes the order.
3. **The F32 router reproduces the CPU's dot order** (eight lanes, S19-R013), so the logits usually match bit for bit.
   It is not guaranteed: the device compiler may fuse a multiply and an add.

## Alternatives considered

- *Require exact set equality on every token.* Fails on real near-ties from rounding, which are legitimate. Rejected.
- *f64 softmax on the device.* WGSL f64 is not portable (the target is RADV; other adapters differ). Not chosen for G2;
  revisit if a real run shows flips.
- *Loosen the output tolerance when a flip happens, with no routing check.* Hides a wrong expert behind an output
  bound. Rejected: the routing rule checks the selection on its own, so a bad expert fails the test.
- *Read the router logits back and select on the host.* Breaks S19-R001 (one submission and one readback per token).

## What would invalidate it

- A real model (or a long corpus) where flips are frequent, or a flip with a gap above the margin. Then the margin or the
  softmax precision needs to change, and the S19-R019 counts say which.
- Measured device probability error above about 1e-6 relative on another adapter or driver. The margin then needs to
  grow, or the softmax must match the f64 sum.
- WGSL f64 becoming portable on the target. Then the softmax can match the CPU sum exactly.

## Consequences

- Flips are counted and printed per shape; on the test shapes there were 0 flips and 3 near-tie tokens (exact ties).
- The layer test cannot detect a wrong tie order by itself (a tie is an accepted selection); the per-op `route` test does.
- The CPU reference (`tests/common/moe_ref.rs`) uses engine functions only, so the comparison does not depend on a
  re-implementation of the routing.
