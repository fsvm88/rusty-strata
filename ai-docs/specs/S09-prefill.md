# S09: Prompt processing (prefill)

Status: **implemented and tested.** Batched prefill is bit-identical to token-by-token on the synthetic fixtures and on the real Qwen3.6 file, with chunked prefill, progress and cancellation.

## Purpose
Read a prompt (up to the full context) into the sequence state quickly, in large chunks, while producing exactly the state sequential single-token processing would.

## Sources
Upstream `docs/HOW_IT_WORKS.md` ("reading long texts": chunks up to 8,192 tokens; the next layer's experts stream while the current layer's attention runs), `docs/DETAILS.md`, `docs/PROMPT_CACHE_TAIL.md`.

## Requirements
- **S09-R001 Equivalence:** processing a prompt in chunks of any sizes yields the same final state and last-position logits (within S11 tolerance) as processing it token by token (the S04 chunk-invariance invariant; for DeltaNet layers the chunked algorithm equals the recurrence).
- **S09-R002 Chunking:** configurable chunk size (`serve --prefill auto|N`, config `model.prefill`); auto picks by VRAM/RAM; chunk boundaries are also candidate checkpoint boundaries (S10); a short final suffix (`--short-read`) is processed in decode-like mode. **Not met:** on the CPU engine `auto` is a fixed 64 tokens and there is no `--short-read`.
- **S09-R003 Only the last position's logits are needed** unless a caller asks for more: skip the output head for all other positions.
- **S09-R004 Progress reporting:** a per-chunk progress report feeding SSE keep-alive/`prompt_progress` (**S12-R015**) and cancellation checks between chunks (**S12-R016**).
- **S09-R005 MoE in prefill:** tokens in a chunk are grouped by expert (one read per expert per chunk); experts missing from VRAM may be streamed layer-ahead or computed on the CPU.
- **S09-R006 Memory:** activations for a chunk are bounded by `chunk × width`; the chunk size is reduced automatically on OOM (typed error, retry smaller), never an abort. **Not met** for real allocation failures: the CPU engine's halving retry is driven only by the `prefill_probe` test seam, which is `None` in production.
- S09-R007 (informative) **Targets (upstream, RTX 5070 / Ryzen 5 7600):** 285-571 tokens/s prompt processing, >1,000 tokens/s on long documents in large chunks. Not a requirement for the CPU engine.

## Tests
Chunk invariance on the synthetic model (random partitions), cancellation between chunks, OOM retry with an injected failure, progress monotonicity (`strata-server/tests/prefill_chunk.rs`, `progress.rs`).
