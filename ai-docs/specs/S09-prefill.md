# S09: Prompt processing (prefill)

Status: **R001 implemented**: `Qwen35Moe::forward_batch` (chunked prefill; batched projections and expert-grouped MoE; recurrent state and attention sequential) is bit-identical to token-by-token for any chunk partition, tested on a synthetic model with F32 and Q8_0 weights; real model: 22-token prompt 8.45 s -> 3.08 s, 275-token tool prompt 42 s total. **R002 implemented** (partly): `model.prefill` and `--prefill <N|auto>` (serve, launch) set the prompt tokens per prefill pass on the CPU engine; `auto` = fixed 64, no VRAM/RAM-based sizing; `--short-read` not done; chunk boundaries are not checkpoint boundaries yet (S10). Tests: `strata-server/tests/prefill_chunk.rs` (parsing; identical tokens for chunk 1 and 64 on the tiny qwen4exp fixture with a 40-token prompt, not a real model), config test in `strata-config/tests/config.rs`. R003-R007 not yet. Otherwise shallow. Crate target: `strata-engine` (prefill module).

## Purpose
Read a prompt (up to the full context) into the sequence state quickly, in large chunks, while producing exactly the state sequential single-token processing would.

## Sources studied
`docs/HOW_IT_WORKS.md` ("reading long texts": chunks up to 8,192 tokens; next layer's experts stream over PCIe while the current layer's attention runs), `docs/DETAILS.md` (prefill options), `docs/PROMPT_CACHE_TAIL.md`, config args `--prefill auto`, `--short-read` mention; `src/prefill` file list (prefill.cpp, GEMM and fused-MoE kernels). Not read: any prefill source.

## Requirements
- **S09-R001 Equivalence:** processing a prompt in chunks of any sizes `c1, c2, ...` yields the same final state and last-position logits (within S11 tolerance) as processing it token by token (this is the S04 chunk-invariance invariant; for DeltaNet layers the chunked algorithm equals the recurrence).
- **S09-R002 Chunking:** configurable chunk size (`--prefill auto` or N); auto picks by VRAM/RAM; chunk boundaries are also candidate checkpoint boundaries (S10); a short final suffix (`--short-read`) is processed in decode-like mode.
- **S09-R003 Only the last position's logits are needed** unless a caller asks for more (e.g. logprobs, not supported): skip the output head for all other positions.
- **S09-R004 Progress reporting:** a callback `(tokens_done, tokens_total, elapsed)` per chunk, feeding SSE keep-alive/`prompt_progress` (**S12-R015**) and cancellation checks between chunks (**S12-R016**).
- **S09-R005 MoE in prefill:** tokens in a chunk are grouped by expert (sort by expert, one read per expert per chunk); experts missing from VRAM may be streamed layer-ahead (performance, M4) or computed on CPU ("CPU share" for short prompts, opt-in upstream).
- **S09-R006 Memory:** activations for a chunk are bounded by `chunk × width`; chunk size is reduced automatically on OOM (typed error + retry smaller), never abort.
- **S09-R007 Targets (informative, upstream, RTX 5070/Ryzen 5 7600):** 285-571 tokens/s prompt processing, >1,000 tokens/s on long documents in large chunks; our CPU reference engine is expected to be orders of magnitude slower — not a requirement.

## Tests
Chunk-invariance property tests on the synthetic model (random chunk partitions); cancellation between chunks; OOM retry with an injected allocator failure; progress callback monotonicity.
## Open questions
O1 batched/`batch slots` prefill interplay; O2 vision prefill (deferred).
