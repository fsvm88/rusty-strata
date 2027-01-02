# ADR 0064: fewer submissions for routed layers

Status: **accepted** (user, 2027-01-01). Step A is built. Step B is built for `qwen3moe`, `qwen2moe` and Mixtral and measured on the card
(2027-01-02, "Step B, built and measured" below).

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

## Step A results (2027-01-01)

Decode tok/s before and after, same bench (256-token prompt, 64 generated), single machine:

| Engine | Before | After |
|---|---:|---:|
| `qwen2moe` | 70 | 105 |
| `qwen3moe` 30B | 25 | 29 |
| `qwen35` 35B | 45 | 57 |
| `lfm2` (13,824 MiB budget) | 85 | 133-139 |
| `granite` (13,824 MiB budget) | 41-43 | 58 |
| Mixtral, `nemotron`, `gemma4` | not measured | not measured (synthetic tests only) |

Logits are bit-identical on the synthetic models and the real-file parity lines did not change. `scripts/ci.sh` passed
at `df80ad9b`.

A failure inside a token can leave recurrent or convolution state ahead of the position. The engines do not mark that
themselves: the server's sequence wrapper marks the sequence failed on any step or prefill error and resets it before
the next request. No fault test covers a partial token in the recurrent engines.

## Profile after step A

Temporary host clocks and one GPU timestamp pair per `submit_with` command buffer (not committed), 2 x 64 tokens, first
tokens of each repetition dropped. Wall time is from a run without timestamps, GPU time from a second run with them.
The upload and logits-read submissions are not in the GPU figure.

| ms per token | `qwen2moe` | `lfm2` |
|---|---:|---:|
| wall | 11.11 | 7.93 |
| inside submissions, on the card | 8.63 | 5.55 |
| difference (card idle or outside those submissions) | 2.48 (22%) | 2.38 (30%) |
| of which recording | 0.79 | 0.51 |
| submissions | 25 | 23 |

The `qwen2moe` rate in this run (90 tok/s, repetitions 81-99) is below the 105 above; the spread was not looked at.

- **Step B, rough estimate.** The ceiling is the idle time less the one submit, upload and logits read that remain
  (~0.3 ms). A command buffer recorded once and reused is a requirement: re-recording per token gives back the
  recording time.

  | | `qwen2moe` | `lfm2` |
  |---|---:|---:|
  | reused recording | ~2.2 ms (~20%) | ~2.1 ms (~26%) |
  | recorded per token | ~1.4 ms (~12%) | ~1.6 ms (~20%) |

  Treat these as rough: on `qwen2moe` the idle time is 2.5 ms across the two runs and 3.4 ms within the timestamp run,
  and the run-to-run spread is as large as the gain. Rerun before building. Step B applies only where every expert is
  resident.
- **Alternative:** the next layer's prefix does not depend on the route ids, so it could be recorded while the card
  works and submitted with `start_pair`. It would hide at most the recording time (6-7% of a token) but works at any
  pool size. Not built or measured.
- The Invalidation clause below is met: the card is busy for 78% (`qwen2moe`) and 70% (`lfm2`) of a token. 8.6 ms on `qwen2moe` is well above the 2.6 ms weight floor
  (`research/execution-plans.md` section 3); the cause is not identified.

**Recommendation then** (the user has since queued step B): defer step B and write the chunked prefill spec next (`execution-plans.md` item 6,
estimated 10x or more on prompt speed for `lfm2`, `granite`, `gemma4`, `nemotron`).

## Profile again (2027-01-02, after the barrier joins)

Host time inside `submit` against wall time, over 1,500 submissions during a 400-token decode (temporary counters, not
committed): `qwen2moe` 91%, `lfm2` 91%, `granite` 93%; 41 to 55 us a submission outside. So about 7 to 9% of a token is
outside submissions (25 of them), and step B can save that plus the latency inside each submission, which this does not
measure. The estimate above (12 to 26%) is out of date; an upper bound near 15% is this page's judgement, not a
measurement. Decode rates in this run: `qwen2moe` 84, `lfm2` 97 to 104, `granite` 38 to 40 tok/s.


## Step B as built (2027-01-02)

S19-R191, in `routed_gqa.rs`; measured later the same day (next section).

- A decode token goes into one submission: per layer the step A prefix (the router already writes the ids on the card),
  the experts through the existing `matvec_q8_0_rows_ids` and `kquant_matvec_rows_ids` kernels, the same combine; then
  the head. No new shader.
- The command buffer is **recorded again for every token** (about 0.5-0.8 ms in the first profile). Reusing one is not
  built.
- Covered: `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, one kind and shape across a layer's experts. The kinds may differ
  between layers and between gate, up and down. `F32`/`F16`, `IQ4_NL`, `Q2_K` (the real Mixtral file) and the rest stay
  on step A.
- **One id-taking kernel for both paths** for k-quants: a decode token reads them with `kquant_matvec_rows_ids` whoever
  chose the expert. Step A writes the ids and addresses of each batch into mapped buffers and dispatches one expert at a
  time, so **step A's one-token k-quant kernel changed and its speed is unmeasured**. `Q8_0` is `precise` in both
  kernels and step A keeps its own for it. Prompt chunks (more than one row) still use `kquant_matvec_t`. Bit identity
  is asserted by the `synthetic_card_routed_*` tests (no run is recorded here).
- The address table and the id buffers are allocated at open, before the experts take what is left.
- Route counts, hits and recency: after the token the ids of all layers are read and passed through
  `Experts::run_batches` with nothing to run.
- Found on the way, not changed: `kquant_matvec_ids` (used by `deepseek2`) takes `cols / 256` activation blocks per slot
  for `per_slot`, but `IQ4_NL` has 32-value blocks, so an `IQ4_NL` down matrix would read the wrong activation for every
  slot but the first (from reading the shader; not reproduced).

## Step B, built and measured (2027-01-02)

For `qwen3moe`, `qwen2moe` and Mixtral (S19-R191). Server, three alternations, 200 tokens, the same reply: `qwen2moe`
Q4_K_M (every expert resident) 94-98 to 136-140 tok/s (+42%); `qwen3moe` 30B (not resident, so step A, with its
one-token k-quant experts on the id kernel now) 50.7-51.7 to 49.9-51.7. A governor shrink to no experts and back kept the
reply and returned to full speed. The command buffer is recorded again for every token.

