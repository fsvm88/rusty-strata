# 0014: Residency with a CPU fallback by layer split (not expert streaming)

Status: **accepted for the layer split; built as a test-only harness** (spec S19 R060..R067, G3c steps 1 to 3). The device prefix stack, the hybrid engine (`K = 0`, `0 < K < N`, `K = N`), the parity tests, the device-loss replay (R065, D9, D10), the free-VRAM read and the `Auto` retry on device allocation failure (R063, D11, D12) exist on synthetic files. Not built: timing per `K` (R066 e). Step 2 changed one point of this ADR: the embedding is gathered on the device for `K > 0`, not on the CPU (spec D1). The numbers below are still the inputs; no timing of the split exists. Supersedes the expert-level fallback sketched in S19-R011 and the G3 milestone line.

## Context

`GpuEngine::new` refuses a model whose plan exceeds the budget (`WouldExceedBudget`, S19-R053). The device token is one
submission that computes the routes on the device (S19-R013, ADR 0010), so an expert that is missing cannot be fetched
in the middle of a token without a readback between layers. The S08 expert plan (R011) can choose which experts are
resident, but the device has no way to fetch the others mid-token. The fallback has to be decided per layer or per token.

## Options and costs

- **A. Layer split.** Layers `0..K` on the device, `K..N` and the head on the CPU, one hidden-state crossing per token.
  Per token about `K*d + t_rt + (N-K)*c`, with `t_rt` = 80 us (measured, ADR 0009) and `d`, `c` the per-layer times
  (guess: 0.24 ms and 1.85 ms, from the G3a bench shares). The time beats the CPU alone when `K * (c - d) > t_rt`, which
  holds for any `K >= 1` at the guessed `d` and `c`. The round trip is the same one G3b pays, because the readback replaces the token readback: no extra round
  trip. Cost to build: the CPU partial forward in three families (S19-R061), a prefix stack (S19-R062), a per-layer plan
  (S19-R063), replay on loss (S19-R065).
- **B. Per-expert streaming.** The device stops after the router of each MoE layer, reads back the routes, the host
  uploads the missing experts and the device continues. Cost: `N` readbacks per token, so `N * 80 us` before any upload
  (guess: 48 layers gives 3.8 ms; the upload bandwidth is not measured on this machine). It breaks one submission per
  token (S19-R043, S19-R054) and needs residency snapshots per layer (S08-R012). Rejected for now.
- **C. Refuse, and `--device auto` runs the CPU.** No code, no speedup for a model that does not fit. This is already
  the G5 `auto` rule (S19 "Config"). It is option A with `K = 0`.

## Decision

Build A (S19-R060..R067) and keep C as its `K = 0` case. A at `K = N` is the G3b path, so there is one code path per
`K`, not two. Expert-level placement (S08-R013, R016) stays deferred: it needs option B's readbacks, and the layer split
does not need them.

## How K is chosen and what is kept where

`K` is the largest prefix whose G3b-style plan fits `min(budget, cap)` (S19-R063). The cap is the 14 GiB user cap of the
G3c session goal. On testbox the card is 16 GB (vendor figure) with 2.9 GB in use by other clients (measured, S19-R045),
so 14 GiB alone does not fit: the loader must also read a free-VRAM figure. Device layers keep f32 KV on the device, CPU
layers keep KV in the CPU `SeqState` with the configured `KvFormat`, one position counter for both (S19-R064).

## Alternatives considered (not chosen)

- **Run the whole model on the CPU when it does not fit (C alone).** Correct, and it is the default under `auto`. It gives
  no device speed for a model that is partly fitting, which is the case A addresses.
- **A device head with a CPU tail in the middle.** Impossible in that order: the head comes after the CPU layers, so it
  would need a second crossing back to the device per token. The head stays on the CPU when `K < N`.

## What would invalidate this

- The CPU head at a real vocabulary (qwen3moe-class, >100k rows) costs more per token than the layers the split saves.
  Not measured: the synthetic vocabulary is 4096. If so, the head needs its own split or a device head at `K < N`.
- A device-to-host copy of the residual costs much more than the 80 us round trip (measured only for a 4-byte copy).
- The CPU per-layer time is far from the 1.85 ms guess on real expert sizes (the bench shape is 2048 hidden, 4 layers).
- A real driver loss that wgpu reports differently from the forced `Gpu::destroy` in tests (S19-R038 says it is not reproduced).
- A model family whose CPU forward cannot be split without changing its numbers (then A is refused for that family).

## Measured vs guess

- Measured: 80 us round trip, 5.5 to 7.2 us dispatch gap (ADR 0009); G3a 1336 / 975 / 7394 us; G3b 1116 vs 3646 us per token.
- Guess: `d`, `c` (linear extrapolation), the 3.8 ms for option B, the replay cost on loss, the mmap page cost of the CPU
  side after a fallback.
