# Glossary

- **Expert / MoE**: a model layer made of many small FFNs; a router picks a few per token.
- **Expert cache / expert store**: routed experts held in VRAM; the others come from host RAM or the file.
- **Offload**: the CPU engine runs the model and sends some matrix products to the card (`nemochonk`).
- **MTP**: a draft layer built into the model, used for speculative decoding.
- **Prompt lookup**: drafting tokens by copying from earlier context (n-gram match).
- **DeltaNet**: the linear-attention mixer some Qwen layers use instead of attention.
- **QSA**: the sparse attention of `qwen4exp` (S04).
- **PLE**: the per-layer embedding table of `qwen4exp`, streamed from SSD by default.
- **IQ2_XS / Q2_0 / IQ3_S ...**: GGUF quantisation formats.
- **Oracle**: the implementation expected values come from: llama.cpp (`tools/oracle/`) or `strata-reference`.
- **Routing flip / tie margin**: a device top-k selection that differs from the CPU's exact one, and the probability
  difference inside which that is allowed (ADR 0010).
- **Teacher forcing**: a comparison feeds both sides the same token, so one disagreement does not change later inputs.
- **Cooperative matrix**: `VK_KHR_cooperative_matrix`, the matrix-core operation used for prompt GEMM and attention.
- **Rpad**: the query-row count of a prompt attention chunk rounded up to the workgroup's row tile.
- **Split-KV attention**: attention over a long cache cut into cell ranges, merged by running (max, sum) pairs.
- **int8 KV**: cache cells as int8 with one f32 scale per (cell, KV head) row.
- **`rewind_rows`**: recurrent-state points kept per verify-window row, so rejected drafts rewind without replay.
