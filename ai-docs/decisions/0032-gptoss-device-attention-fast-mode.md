# 0032: gpt-oss attention and KV cache on the device (fast mode only)

Status: accepted (user: "go ahead one by one" on the open list; follows ADR 0031).

## Context
After ADR 0031 the last host step of a gpt-oss layer was the attention core (CPU engine `attend_projected`): one readback and one upload per
layer, and an O(context) rebuild of a dequantised K buffer and a transposed V buffer on every token (decode 124 tok/s at 64 context fell to
44 at 544).

## Decision
In fast mode, when ADR 0031's device routing is on, the device KV cache is f32 and unwindowed, the head size divides 256 and the prefill
scores (16 rows x heads x context f32) fit 256 MiB, the device layers' attention runs on the device:
- the projections' biases (`add_inplace`/`add_bias_rows`), the existing rope launches (the CPU engine's (cos, sin) table, so YaRN scaling is
  the host's), `kv_append_rows` into a per-layer device cache (`dense_seq::Kv`, `[cell][n_kv * head_dim]` f32);
- a new kernel `k_attention_sink` (S11/S24): block per (head, token row), scores, a softmax over the scores and the head's sink logit
  (the sink takes mass, adds no value row), the sliding window as a range start (newest `n_swa` cells), parallel float order, `expf`;
- decode and the chunked prefill both use it (prefill rows attend to `base + r + 1` cells); routing and activation of the prefill chunk stay
  on the host as before.
The slot save/restore, `truncate_to`, `reset` and the KV usage report go through `dense_seq` (`read_state`, `install_state`, `kv_usage`) as for
the qwen3 family, so a slot file is the same host `SeqState` it always was. The CPU tail of a split model keeps the host cache.
`STRATA_HIP_EXACT=1` and any case failing the conditions keep ADR 0025's host core, untouched.

## Consequences
Not bit-identical to the CPU engine (parallel float order): synthetic gpt-oss over a window crossing, F32 and MXFP4 experts, worst 3e-6 of scale
(prefill, slot round trip and rollback checked within 5e-2 by `the_device_attention_prefills_saves_restores_and_rolls_back_like_the_cpu_engine`).
gpt-oss-20b MXFP4, all layers, 12288 MiB cap, one run each: decode 124 / 119 / 96 tok/s at 64 / 512 / 2048 prompt tokens (was 77 / 44 / not
measured), prefill 215 to 231 tok/s (was 135 / 43). Greedy text on the chat prompt equals exact mode's first 48 tokens.
The device cache costs video memory the VRAM planner (`plan_split`) does not count: context x 4 KB x 24 layers in f32 (about 100 MB at 1k, 400 MB
at 4k tokens): not measured against a tight budget.

## What would invalidate this
A quality loss from the parallel float order on a real benchmark; a model with a head size not dividing 256 (falls back to the host core).

## Not done
KV formats other than f32 and the KV window on this path (they fall back); the prefill's expert routing and activation on the device.
